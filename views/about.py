import streamlit as st

from core.data import get_model
from core.ui import card, hero

TEAM = ["Rudradip Mukherjee", "Shashwata Banerjee", "Moumita Dholey", "Saheli Roy", "Trisha Samanta", "Saptadip Shee"]
STEPS = [
    ("Data understanding", "32,581 loan records · 11 features + 1 target (default = 1)."),
    ("Preprocessing", "Removed 165 duplicates, impossible ages / employment lengths and rows with no employment data → 31,522 clean records. Missing interest rates filled with the median for the loan grade."),
    ("Exploratory analysis", "Found class imbalance (78 : 22) and strong links between default and loan grade, loan-to-income and prior default."),
    ("Feature engineering", "Log income, employment ÷ age, credit history ÷ age, interest burden (rate × loan share), ordinal grade, one-hot home ownership and purpose."),
    ("Modelling", "Logistic Regression, Random Forest and XGBoost compared with 5-fold cross-validation; XGBoost tuned with randomised search."),
    ("Calibration & policy", "Probabilities calibrated with Platt scaling; four risk bands and a decision threshold set on a validation split."),
    ("Explainability", "TreeSHAP gives a per-applicant breakdown that adds up exactly to the model score."),
]


def render():
    m = get_model()
    hero("About the project", "Explainable Credit Risk Assessment",
         "Department of Computational Sciences (MCA), Brainware University · Guide: Partha Pratim Dasgupta")
    a, b = st.columns([7, 5], gap="large")
    with a, card("p"):
        st.markdown("### Methodology")
        html = "".join(f'<div class="step"><div class="n">{i}</div><div><b>{t}</b><br><span>{d}</span></div></div>' for i, (t, d) in enumerate(STEPS, 1))
        st.markdown(html, unsafe_allow_html=True)
    with b:
        with card("team"):
            st.markdown("### Team")
            for t in TEAM:
                st.markdown(f"- {t}")
        st.write("")
        with card("tech"):
            st.markdown("### Tech stack")
            st.markdown("Python · pandas · scikit-learn · XGBoost (TreeSHAP) · Plotly · Streamlit")
        st.write("")
        with card("lim"):
            st.markdown("### Limitations")
            st.markdown("""
- Trained on a public, anonymised dataset — not a production lending book.
- Loan grade and interest rate are strong predictors; in real life they are themselves outputs of a risk process.
- The dataset has a very sharp pattern: every renter borrowing more than 30% of income defaulted. The model learns this, which is why risk can jump abruptly in the what-if chart; real portfolios are rarely this clean.
- Age is a model input here for academic study; many jurisdictions prohibit age-based credit decisions.
- Intended as **decision support**, not automated approval.
""")
