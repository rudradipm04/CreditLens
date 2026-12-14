# CreditLens — Explainable Credit Risk Assessment
MCA Major Project · Brainware University · Department of Computational Sciences

A loan-default prediction system that doesn't just say *yes/no* — it explains **why**.

## Run it (3 commands)
```bash
pip install -r requirements.txt
python train.py            # trains the model, writes ./models  (≈2 min)
streamlit run app.py       # opens http://localhost:8501
```
A trained model is already included in `models/`, so you can skip `train.py` and run the app directly.

## What's inside
```
app.py              entry point + top navigation
train.py            full ML pipeline (clean → engineer → compare → tune → calibrate → evaluate)
core/features.py    cleaning rules + feature engineering (shared by training AND app)
core/model.py       scoring, decision policy, TreeSHAP explanations
core/ui.py          design system (colours, CSS, gauge, chart styling)
views/              one file per page: assess · batch · insights · performance · about
data/               credit_risk_dataset.csv
models/             xgb_model.json, credit_model.joblib, metrics.json
```

## Pages
| Page | Purpose |
|---|---|
| **Assess** | Enter one applicant → default probability, decision, TreeSHAP "why this score", what-if loan curve |
| **Batch Scoring** | Upload a CSV → score every row, download results |
| **Portfolio Insights** | EDA dashboard (risk drivers, distributions, data-quality funnel) |
| **Model Lab** | Model comparison, ROC/PR, confusion matrix, calibration, risk bands, global SHAP |
| **About** | Methodology, team, limitations |

## Pipeline (maps to your review slides)
1. **Cleaning** – 32,581 → remove 165 duplicates, impossible age/employment, missing employment → **31,522** rows.
2. **Imputation** – missing interest rate → median of that loan grade (learned on train split only → no leakage).
3. **Feature engineering** – log income, employment/age, credit-history/age, interest burden, ordinal grade, one-hot categoricals.
4. **Imbalance (78:22)** – class weights during training + tuned decision threshold + probability calibration.
5. **Models** – Logistic Regression (baseline), Random Forest, XGBoost; 5-fold CV; XGBoost tuned with RandomizedSearchCV.
6. **Calibration** – Platt scaling so "30%" really means ≈30%.
7. **Explainability** – TreeSHAP (XGBoost `pred_contribs`): exact per-feature contributions for each applicant.

## Results (held-out test set, 6,305 loans)
ROC-AUC **0.952** · Gini 0.904 · KS 0.753 · Precision 95.8% · Recall 74.0% · F1 0.835
Risk bands: observed default rate **2.8% → 16.3% → 29.0% → 95.8%** (Low → Very high).

## Likely viva questions
- **Why XGBoost?** Best CV and test AUC of the three; handles non-linear interactions; native TreeSHAP.
- **Why accuracy isn't the main metric?** 78:22 imbalance — a model that always says "repay" gets 78%. We use AUC, PR-AUC, recall, KS.
- **How do you prevent leakage?** Split first; imputation values, tuning and calibration use training/validation only; test set touched once.
- **Why calibrate?** Class weighting distorts probabilities; calibration makes the displayed risk % trustworthy.
- **Why the sudden jump in the what-if chart?** The dataset contains a sharp pattern (renters borrowing >30% of income all defaulted); the model learned it. Noted as a limitation.
- **Fairness?** Age is an input for academic study; real lenders may be legally barred from using it. Listed under limitations.
