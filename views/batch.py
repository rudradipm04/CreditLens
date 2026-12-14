import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data import get_model
from core.features import RAW_COLS, GRADES, HOME, INTENT
from core.ui import BAND_COLOR, card, hero, kpi_row, style

REQUIRED = [c for c in RAW_COLS if c != "loan_percent_income"]
BANDS = ["Low risk", "Moderate risk", "High risk", "Very high risk"]


def _template():
    return pd.DataFrame([
        [27, 55000, "RENT", 4, "PERSONAL", "B", 9000, 10.9, "N", 4],
        [35, 90000, "MORTGAGE", 10, "HOMEIMPROVEMENT", "A", 7000, 7.5, "N", 9],
        [22, 28000, "RENT", 1, "MEDICAL", "E", 14000, 17.0, "Y", 2],
    ], columns=REQUIRED)


def _validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return f"Missing columns: {', '.join(missing)}"
    bad = []
    if not df.person_home_ownership.isin(HOME).all(): bad.append(f"person_home_ownership must be one of {HOME}")
    if not df.loan_intent.isin(INTENT).all(): bad.append(f"loan_intent must be one of {INTENT}")
    if not df.loan_grade.isin(GRADES).all(): bad.append("loan_grade must be A–G")
    if not df.cb_person_default_on_file.isin(["Y", "N"]).all(): bad.append("cb_person_default_on_file must be Y or N")
    if df[["person_age", "person_income", "person_emp_length", "loan_amnt", "cb_person_cred_hist_length"]].isna().any().any():
        bad.append("age, income, employment length, loan amount and credit history cannot be blank")
    return "; ".join(bad) or None


def render():
    m = get_model()
    hero("Batch scoring", "Score a whole portfolio at once",
         "Upload a CSV of applications and get a default probability, risk band and decision for every row.")
    a, b = st.columns([7, 5], gap="large")
    with b, card("t"):
        st.markdown("### Need a template?")
        st.caption("Required columns (loan_int_rate may be blank — it is filled from the loan grade).")
        st.dataframe(_template(), hide_index=True, width="stretch")
        st.download_button("Download template CSV", _template().to_csv(index=False), "credit_template.csv", "text/csv", width="stretch")
    with a, card("u"):
        st.markdown("### Upload applications")
        f = st.file_uploader("Drop a CSV file here", type="csv", label_visibility="collapsed")
        use_sample = st.toggle("Demo mode: 500 random rows from the dataset (seen during training, so scores look optimistic)", value=f is None)
        df = None
        if f is not None:
            df = pd.read_csv(f)
        elif use_sample:
            df = pd.read_csv("data/credit_risk_dataset.csv").dropna(subset=["person_emp_length"]).query("person_age<=100 and person_emp_length<=60").sample(500, random_state=1)
        if df is not None:
            err = _validate(df)
            if err:
                st.error(err); df = None

    if df is None:
        return
    df = df.reset_index(drop=True)
    if "loan_percent_income" not in df.columns or df.loan_percent_income.isna().any():
        df["loan_percent_income"] = (df.loan_amnt / df.person_income).round(4)
    p = m.predict_pd(df[RAW_COLS])
    res = df.copy()
    res["default_probability"] = (p * 100).round(2)
    res["risk_band"] = [m.decision(x)[1] for x in p]
    res["decision"] = [m.decision(x)[0] for x in p]

    st.write("")
    counts = res.risk_band.value_counts().reindex(BANDS).fillna(0).astype(int)
    kpi_row([("Applications", f"{len(res):,}", "scored"), ("Avg. default risk", f"{p.mean()*100:.1f}%", "portfolio"),
             ("Approve", f"{(res.decision.str.startswith('Approve')).mean()*100:.0f}%", "approve / with conditions"),
             ("Manual review", f"{(res.decision=='Manual review').mean()*100:.0f}%", "needs underwriter"),
             ("Decline", f"{(res.decision=='Decline').mean()*100:.0f}%", "very high risk")])
    st.write("")
    a, b = st.columns([4, 7], gap="large")
    with a, card("v"):
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.65, marker_colors=[BAND_COLOR[x] for x in counts.index], sort=False, textinfo="percent"))
        style(fig, h=300, legend=True).update_layout(title="Risk band mix", legend=dict(orientation="h", y=-.05))
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})
    with b, card("w"):
        st.markdown("### Results")
        cols = ["default_probability", "risk_band", "decision"] + REQUIRED
        st.dataframe(res[cols].sort_values("default_probability", ascending=False), hide_index=True, width="stretch", height=300,
                     column_config={"default_probability": st.column_config.ProgressColumn("Default risk %", min_value=0, max_value=100, format="%.1f%%")})
        st.download_button("Download scored results (CSV)", res[cols].to_csv(index=False), "scored_applications.csv", "text/csv", type="primary", width="stretch")
