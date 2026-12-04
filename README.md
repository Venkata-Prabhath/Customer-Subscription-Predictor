# 🛍️ Customer Subscription Prediction — End-to-End ML Project

> 👨‍💻 **Developed by [Prabhath](https://github.com/prabhath)** ✨

Predicts whether an e-commerce customer is a **subscribed loyalty member** based on their
purchase profile (age, spend, frequency, discounts, payment method, etc.), deployed as an
interactive **Streamlit** app.

Built on the [Customer Shopping Trends dataset](https://www.kaggle.com/datasets/iammustafatz/dataset-customer-shopping-trends) (3,900 customers, 18 features).

## 🎯 Business problem

Retention is cheaper than acquisition. If we can score how likely a customer is to be an
engaged, subscribed member, the marketing team can (a) target non-members with loyalty
offers and (b) find premium upsell candidates. This app turns raw customer records into an
actionable subscription probability.

## 📁 Project structure

```
ml-subscription-predictor/
├── app.py                  # Streamlit application (4 pages)
├── train_model.py          # Full training pipeline (clean → compare → tune → evaluate → save)
├── requirements.txt
├── .streamlit/config.toml  # App theme
└── artifacts/              # Created by train_model.py
    ├── model.pkl               # Trained sklearn Pipeline (preprocessor + model)
    ├── metrics.json            # All evaluation metrics
    ├── training_columns.json   # Feature schema for the app
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

## 🧠 ML approach

| Step | Detail |
|---|---|
| Cleaning | Median-impute review ratings per category; drop duplicate `promo_code_used`; lowercase columns |
| Features | Numeric scaling + one-hot encoding via `ColumnTransformer` (no data leakage — inside the pipeline) |
| Models compared | Logistic Regression, Random Forest, XGBoost |
| Validation | Stratified 5-fold cross-validation, scored on ROC-AUC |
| Tuning | `GridSearchCV` on the best model |
| Evaluation | Held-out 20% test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix |

## 🚀 Run locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (creates artifacts/)
python train_model.py

# 3. Launch the app
streamlit run app.py
```

## ☁️ Deploy to Streamlit Community Cloud (free)

1. Push this repo (with the `artifacts/` folder and the dataset at `../customer_shopping_behavior.csv`
   — or copy the CSV inside this folder and adjust `DATA_PATH` in `app.py`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo.
3. Main file: `app.py` → **Deploy**. Done — you get a public URL for your resume.

## 📊 Streamlit app features

- **🔮 Predict** — enter a customer profile, get a live subscription-probability gauge plus a business recommendation
- **📦 Batch Predict** — upload a CSV of customers, download scored predictions
- **📊 Data Insights** — supporting EDA (subscription rates by segment)
- **📈 Model Performance** — metrics, confusion matrix, ROC curve, feature importances

## 🧑‍💼 Interview talking points

- Why ROC-AUC over accuracy for model selection
- How the `Pipeline`/`ColumnTransformer` prevents data leakage
- Class balance (~27% subscribed) and why precision/recall matter for campaign targeting
- Feature importance → which levers actually drive membership
