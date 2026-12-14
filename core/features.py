"""Cleaning + feature engineering shared by training and the live app.

Keeping this in ONE place guarantees the app transforms an applicant exactly
the way the model was trained (no train/serve skew).
"""
import numpy as np
import pandas as pd

GRADES = ["A", "B", "C", "D", "E", "F", "G"]
HOME = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENT = ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]

RAW_COLS = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length",
]

# Human-friendly names used everywhere in the UI
LABELS = {
    "age": "Age",
    "income_log": "Annual income",
    "emp_length": "Employment length",
    "loan_amnt": "Loan amount",
    "int_rate": "Interest rate",
    "loan_pct_income": "Loan as % of income",
    "cred_hist": "Credit history length",
    "grade_num": "Loan grade",
    "prior_default": "Prior default on file",
    "emp_to_age": "Employment / age ratio",
    "hist_to_age": "Credit history / age ratio",
    "interest_burden": "Interest cost as % of income",
    **{f"home_{h}": f"Home ownership: {h.title()}" for h in HOME},
    **{f"intent_{i}": f"Purpose: {i.replace('DEBTCONSOLIDATION','Debt consolidation').replace('HOMEIMPROVEMENT','Home improvement').title()}" for i in INTENT},
}


def clean(df: pd.DataFrame):
    """Cleaning rules from Project Review 2. Returns (clean_df, report)."""
    report = {"raw_rows": len(df)}
    df = df.drop_duplicates()
    report["after_duplicates"] = len(df)
    df = df[df["person_age"] <= 100]
    df = df[df["person_emp_length"].isna() | (df["person_emp_length"] <= 60)]
    report["after_invalid"] = len(df)
    df = df.dropna(subset=["person_emp_length"])
    report["clean_rows"] = len(df)
    return df.reset_index(drop=True), report


def engineer(df: pd.DataFrame, grade_rate_median: dict) -> pd.DataFrame:
    """Raw applicant columns -> model-ready numeric matrix (fixed column order)."""
    d = df.copy()
    # Missing interest rate -> typical rate for that grade (learned on training data)
    d["loan_int_rate"] = d["loan_int_rate"].fillna(d["loan_grade"].map(grade_rate_median))

    out = pd.DataFrame(index=d.index)
    out["age"] = d["person_age"].astype(float)
    out["income_log"] = np.log1p(d["person_income"].astype(float))
    out["emp_length"] = d["person_emp_length"].astype(float)
    out["loan_amnt"] = d["loan_amnt"].astype(float)
    out["int_rate"] = d["loan_int_rate"].astype(float)
    out["loan_pct_income"] = d["loan_percent_income"].astype(float)
    out["cred_hist"] = d["cb_person_cred_hist_length"].astype(float)
    out["grade_num"] = d["loan_grade"].map({g: i + 1 for i, g in enumerate(GRADES)}).astype(float)
    out["prior_default"] = (d["cb_person_default_on_file"] == "Y").astype(float)
    # engineered ratios
    out["emp_to_age"] = out["emp_length"] / out["age"]
    out["hist_to_age"] = out["cred_hist"] / out["age"]
    out["interest_burden"] = out["int_rate"] * out["loan_pct_income"]
    for h in HOME:
        out[f"home_{h}"] = (d["person_home_ownership"] == h).astype(float)
    for i in INTENT:
        out[f"intent_{i}"] = (d["loan_intent"] == i).astype(float)
    return out


def applicant_frame(age, income, home, emp, intent, grade, amount, rate, default_on_file, hist):
    """Build a one-row raw DataFrame from UI inputs."""
    return pd.DataFrame([{
        "person_age": age, "person_income": income, "person_home_ownership": home,
        "person_emp_length": emp, "loan_intent": intent, "loan_grade": grade,
        "loan_amnt": amount, "loan_int_rate": rate,
        "loan_percent_income": round(amount / max(income, 1), 4),
        "cb_person_default_on_file": default_on_file, "cb_person_cred_hist_length": hist,
    }])
