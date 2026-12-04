"""
Customer Subscription Prediction — Training Pipeline
=====================================================
End-to-end, reproducible training script:
  1. Load + clean data (same steps as the EDA notebook)
  2. Preprocess with a ColumnTransformer pipeline (no leakage)
  3. Compare 3 models with stratified 5-fold cross-validation
  4. Tune the best model
  5. Evaluate on a held-out test set
  6. Save: model pipeline, metrics, plots, feature importances

Run:  python train_model.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
ARTIFACTS_DIR = "artifacts"
DATA_PATH = os.path.join("..", "customer_shopping_behavior.csv")

# ------------------------------------------------------------------
# 1. Load + clean  (mirrors Customer_Shopping_Behavior_Analysis.ipynb)
# ------------------------------------------------------------------

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Fill the few missing review ratings with the per-category median
    df["Review Rating"] = df.groupby("Category")["Review Rating"].transform(
        lambda x: x.fillna(x.median())
    )

    # Standardize column names
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df = df.rename(columns={"purchase_amount_(usd)": "purchase_amount"})

    # 'Discount Applied' and 'Promo Code Used' are identical -> drop one
    df = df.drop(columns=["promo_code_used"])

    # Feature engineering
    df["purchase_frequency_days"] = df["frequency_of_purchases"].map(
        {
            "Fortnightly": 14, "Bi-Weekly": 14, "Weekly": 7, "Monthly": 30,
            "Quarterly": 90, "Every 3 Months": 90, "Annually": 365,
        }
    )
    # Subscription status is our prediction target (Yes = subscribed member)
    df["target"] = (df["subscription_status"] == "Yes").astype(int)

    # Drop identifier and leak-free training set construction
    df = df.drop(columns=["customer_id", "subscription_status"])
    return df


# ------------------------------------------------------------------
# 2. Preprocessing
# ------------------------------------------------------------------

DROP_COLS = ["item_purchased", "color", "location"]  # very high cardinality, low signal


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    feature_df = df.drop(columns=["target"])
    feature_df = feature_df.drop(columns=DROP_COLS)

    numeric_features = feature_df.select_dtypes(include=np.number).columns.tolist()
    categorical_features = feature_df.select_dtypes(include="object").columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def get_xy(df: pd.DataFrame):
    X = df.drop(columns=["target"] + DROP_COLS)
    y = df["target"]
    return X, y


# ------------------------------------------------------------------
# 3-5. Train, compare, tune, evaluate
# ------------------------------------------------------------------

def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df = load_and_clean(DATA_PATH)
    X, y = get_xy(df)

    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features (after dropping {DROP_COLS})")
    print(f"Target balance: {y.value_counts(normalize=True).round(3).to_dict()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    results = {}
    fitted_pipelines = {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        results[name] = {"cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std())}
        fitted_pipelines[name] = pipe
        print(f"{name:<20} CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    print(f"\nBest model from CV: {best_name}")

    # ---- Hyperparameter tuning of the best model -----------------
    param_grids = {
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
        "Random Forest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3],
        },
        "XGBoost": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        },
    }
    grid = GridSearchCV(
        fitted_pipelines[best_name], param_grids[best_name],
        cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print(f"Best params: {grid.best_params_}")
    print(f"Tuned CV ROC-AUC: {grid.best_score_:.4f}")

    # ---- Held-out test evaluation --------------------------------
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "best_model": best_name,
        "best_params": {k: str(v) for k, v in grid.best_params_.items()},
        "cv_roc_auc": float(grid.best_score_),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred)),
        "test_recall": float(recall_score(y_test, y_pred)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
        "cv_results_all": results,
    }
    print("\n=== Test set performance ===")
    for k in ("test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"):
        print(f"{k}: {metrics[k]:.4f}")
    print("\n", classification_report(y_test, y_pred, target_names=["Not Subscribed", "Subscribed"]))

    # ---- Save artifacts -------------------------------------------
    joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, "model.pkl"))

    # Feature importances (works for tree models; coefficients for LogReg)
    try:
        feature_names = best_model.named_steps["preprocess"].get_feature_names_out()
        estimator = best_model.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
        else:
            importances = np.abs(estimator.coef_[0])
        imp_df = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        imp_df.to_csv(os.path.join(ARTIFACTS_DIR, "feature_importance.csv"), index=False)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(data=imp_df, x="importance", y="feature", hue="feature",
                    ax=ax, palette="viridis", legend=False)
        ax.set_title(f"Top Feature Importances — {best_name}")
        fig.tight_layout()
        fig.savefig(os.path.join(ARTIFACTS_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:  # non-fatal
        print(f"Feature importance extraction skipped: {exc}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Sub.", "Sub."], yticklabels=["Not Sub.", "Sub."])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)")
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {metrics['test_roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Set)"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(ARTIFACTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Store training columns so the app can build the exact input frame
    with open(os.path.join(ARTIFACTS_DIR, "training_columns.json"), "w") as f:
        json.dump({"feature_columns": list(X.columns), "dropped_columns": DROP_COLS}, f, indent=2)

    print(f"\nAll artifacts saved to ./{ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
