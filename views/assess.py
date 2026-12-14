import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data import get_model
from core.features import GRADES, HOME, INTENT, applicant_frame
from core.ui import (BAND_COLOR, DECISION_ICON, GREEN, RED, MUTED, PRIMARY, card, gauge, hero, kpi, style)

INTENT_LABEL = {"EDUCATION": "Education", "MEDICAL": "Medical", "VENTURE": "Business venture", "PERSONAL": "Personal",
                "DEBTCONSOLIDATION": "Debt consolidation", "HOMEIMPROVEMENT": "Home improvement"}
HOME_LABEL = {"RENT": "Rent", "MORTGAGE": "Mortgage", "OWN": "Own", "OTHER": "Other"}

PRESETS = {
    "Strong": dict(age=34, income=92000, home="MORTGAGE", emp=9, hist=10, prior="N", amount=8000, intent="HOMEIMPROVEMENT", grade="A"),
    "Borderline": dict(age=27, income=45000, home="RENT", emp=3, hist=4, prior="Y", amount=13000, intent="PERSONAL", grade="D"),
    "Risky": dict(age=22, income=30000, home="RENT", emp=1, hist=2, prior="Y", amount=15000, intent="MEDICAL", grade="E"),
}


def _sync_rate():
    m = get_model()
    st.session_state.rate = float(round(m.grade_rate_median[st.session_state.grade], 2))


def _apply(p):
    for k, v in p.items():
        st.session_state[k] = v
    _sync_rate()


def _fmt(feature, v):
    if feature == "income_log": return f"${np.expm1(v):,.0f}"
    if feature in ("age", "emp_length", "cred_hist"): return f"{v:.0f} yrs"
    if feature == "loan_amnt": return f"${v:,.0f}"
    if feature == "int_rate": return f"{v:.2f}%"
    if feature == "loan_pct_income": return f"{v*100:.0f}% of income"
    if feature == "grade_num": return f"Grade {GRADES[int(v)-1]}"
    if feature == "prior_default": return "Yes" if v else "No"
    if feature in ("emp_to_age", "hist_to_age"): return f"{v*100:.0f}%"
    if feature == "interest_burden": return f"{v:.1f}% of income"
    return "Yes" if v else "No"


def render():
    m = get_model()
    if "age" not in st.session_state:
        _apply(PRESETS["Borderline"])

    hero("Credit decision engine", "Assess a loan application in seconds",
         "Enter applicant and loan details. CreditLens estimates the probability of default and explains exactly which factors drove the decision.")

    left, right = st.columns([5, 7], gap="large")

    # ------------------------------------------------------------ inputs
    with left:
        with card("form"):
            st.markdown("### Applicant & loan details")
            st.caption("Quick start")
            pc = st.columns(3)
            for c, (name, p) in zip(pc, PRESETS.items()):
                c.button(name, width="stretch", on_click=_apply, args=(p,), key=f"pre-{name}")
            st.divider()
            a, b = st.columns(2)
            a.slider("Age", 18, 80, key="age")
            b.number_input("Annual income ($)", 4000, 2_000_000, step=1000, key="income")
            a, b = st.columns(2)
            a.selectbox("Home ownership", HOME, format_func=HOME_LABEL.get, key="home")
            b.slider("Employment (years)", 0, 40, key="emp")
            a, b = st.columns(2)
            a.slider("Credit history (years)", 2, 30, key="hist")
            b.radio("Prior default on file", ["N", "Y"], format_func=lambda x: "Yes" if x == "Y" else "No", horizontal=True, key="prior")
            st.divider()
            a, b = st.columns(2)
            a.slider("Loan amount ($)", 500, 35000, step=500, key="amount")
            b.selectbox("Purpose", INTENT, format_func=INTENT_LABEL.get, key="intent")
            a, b = st.columns(2)
            a.selectbox("Loan grade", GRADES, key="grade", on_change=_sync_rate)
            b.slider("Interest rate (%)", 5.0, 24.0, step=0.01, key="rate")

    s = st.session_state
    raw = applicant_frame(s.age, s.income, s.home, s.emp, s.intent, s.grade, s.amount, s.rate, s.prior, s.hist)
    p = float(m.predict_pd(raw)[0])
    decision, band = m.decision(p)
    color = BAND_COLOR[band]
    pct_income = s.amount / s.income

    # ------------------------------------------------------------ results
    with right:
        st.markdown(f"""<div class="verdict" style="background:linear-gradient(120deg,{color},{color}dd)">
            <div class="ic">{DECISION_ICON[decision]}</div>
            <div><div class="t">Recommended decision</div><div class="d">{decision}</div>
            <div class="b">{band} · estimated {p*100:.1f}% chance of default</div></div></div>""", unsafe_allow_html=True)
        st.write("")
        with card("gauge"):
            g1, g2 = st.columns([6, 5])
            with g1:
                st.plotly_chart(gauge(p, band, m.band_edges), width="stretch", config={"displaylogo": False, "staticPlot": True})
            with g2:
                st.markdown("&nbsp;")
                kpi("Loan vs income", f"{pct_income*100:.0f}%", "of annual income")
                st.write("")
                kpi("Typical default rate", f"{_grade_rate(m, s.grade)*100:.0f}%", f"for grade {s.grade} loans")

        if pct_income > 0.83 or s.age > 75:
            st.warning("Some inputs fall outside the range the model was trained on (loan > 83% of income or age > 75). Treat the score with caution.")

        with card("why"):
            st.markdown("### Why this score?")
            st.caption("Each bar shows how much a factor pushed this applicant’s risk up (red) or down (green). Computed with TreeSHAP.")
            ex, base = m.explain(raw, top=7)
            ex = ex.iloc[::-1]
            fig = go.Figure(go.Bar(
                x=ex.shap, y=[f"{l}  ·  {_fmt(f, v)}" for l, f, v in zip(ex.label, ex.feature, ex.value)], orientation="h",
                marker_color=[RED if v > 0 else GREEN for v in ex.shap], hovertemplate="%{y}<br>Impact: %{x:+.2f}<extra></extra>"))
            style(fig, h=330)
            fig.update_layout(margin=dict(l=8, r=8, t=8, b=30), xaxis_title="← lowers risk          raises risk →", bargap=0.35)
            fig.add_vline(x=0, line_color="#94A3B8")
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})
            html = ""
            for _, r in ex.iloc[::-1].head(4).iterrows():
                up = r.shap > 0
                html += (f'<div class="reason"><div class="arrow {"up" if up else "down"}">{"▲" if up else "▼"}</div>'
                         f'<div><b>{r.label}</b> ({_fmt(r.feature, r.value)}) '
                         f'{"pushes risk above" if up else "keeps risk below"} that of a typical applicant.</div></div>')
            st.markdown(html, unsafe_allow_html=True)

        with card("whatif"):
            st.markdown("### What could change the outcome?")
            st.caption("Risk if the same applicant requested a different loan amount (all else equal).")
            amounts = np.arange(500, 35001, 500)
            frames = [applicant_frame(s.age, s.income, s.home, s.emp, s.intent, s.grade, int(a), s.rate, s.prior, s.hist) for a in amounts]
            pds = m.predict_pd(pd.concat(frames, ignore_index=True)) * 100
            fig = go.Figure()
            fig.add_hrect(y0=m.threshold * 100, y1=100, fillcolor="#FEE2E2", opacity=.5, line_width=0)
            fig.add_trace(go.Scatter(x=amounts, y=pds, mode="lines", line=dict(color=PRIMARY, width=3), hovertemplate="$%{x:,.0f} → %{y:.1f}%<extra></extra>"))
            fig.add_trace(go.Scatter(x=[s.amount], y=[p * 100], mode="markers", marker=dict(size=13, color=color, line=dict(color="#fff", width=3)),
                                     hovertemplate="Current: %{y:.1f}%<extra></extra>"))
            style(fig, h=250)
            fig.update_layout(xaxis_title="Loan amount ($)", yaxis_title="Default probability (%)", margin=dict(l=8, r=8, t=8, b=8))
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})
            ok = amounts[pds < m.threshold * 100]
            if p >= m.threshold and len(ok):
                st.info(f"Reducing the loan to about **${ok.max():,.0f}** would bring this application below the decline threshold.")
            elif p >= m.threshold:
                st.info("No loan amount in range brings this profile below the decline threshold — other factors dominate.")
            else:
                above = amounts[(amounts > s.amount) & (pds >= m.threshold * 100)]
                msg = "This application is below the decline threshold at the requested amount."
                if len(above):
                    msg += f" Risk rises sharply for requests above about **${above.min():,.0f}**."
                st.success(msg)

    st.markdown('<p class="note" style="text-align:center;margin-top:1.5rem">Decision support only — a human underwriter should make the final call. '
                'Model trained on a public dataset for academic purposes.</p>', unsafe_allow_html=True)


@st.cache_data
def _grade_rate_table():
    d = get_model().metrics["eda"]["by_grade"]
    return {x["name"]: x["rate"] for x in d}


def _grade_rate(m, g):
    return _grade_rate_table()[g]
