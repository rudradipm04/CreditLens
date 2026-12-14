import plotly.graph_objects as go
import streamlit as st

from core.data import get_model
from core.ui import GREEN, INK, MUTED, PRIMARY, RED, AMBER, card, hero, kpi_row, style

CFG = {"displaylogo": False, "displayModeBar": False}
NICE = {"person_age": "Age", "person_income": "Income", "person_emp_length": "Employment length", "loan_amnt": "Loan amount",
        "loan_int_rate": "Interest rate", "loan_percent_income": "Loan % of income", "cb_person_cred_hist_length": "Credit history"}


def _nice(n):
    if n in ("Y", "N"):
        return "Yes" if n == "Y" else "No"
    if len(n) > 1 and n.isupper():
        return n.replace("DEBTCONSOLIDATION", "Debt consol.").replace("HOMEIMPROVEMENT", "Home impr.").title()
    return n


def _rate_bar(rows, title, h=300, horizontal=False):
    rows = list(rows)
    avg = get_model().metrics["eda"]["kpi"]["default_rate"]
    names = [_nice(r["name"]) for r in rows]
    vals = [r["rate"] * 100 for r in rows]
    cols = [RED if v > avg * 100 * 1.25 else (AMBER if v > avg * 100 else GREEN) for v in vals]
    fig = go.Figure(go.Bar(x=vals if horizontal else names, y=names if horizontal else vals, orientation="h" if horizontal else "v",
                           marker_color=cols, text=[f"{v:.1f}%" for v in vals], textposition="outside", cliponaxis=False,
                           customdata=[r["n"] for r in rows], hovertemplate="%{customdata:,} loans<extra></extra>"))
    style(fig, h=h)
    fig.update_layout(title=title, bargap=0.35, margin=dict(l=8, r=30, t=44, b=8))
    (fig.update_xaxes if horizontal else fig.update_yaxes)(showticklabels=False, showgrid=False)
    if horizontal: fig.update_yaxes(autorange="reversed")
    return fig


def _hist(h, title, color=PRIMARY, fmt="{:,.0f}"):
    e = h["edges"]; mids = [(a + b) / 2 for a, b in zip(e[:-1], e[1:])]
    fig = go.Figure(go.Bar(x=mids, y=h["counts"], marker_color=color, width=(e[1] - e[0]) * .9))
    return style(fig, h=260).update_layout(title=title, bargap=0.05)


def render():
    m = get_model(); eda = m.metrics["eda"]; k = eda["kpi"]
    hero("Portfolio insights", "What the data says about default risk",
         "Exploratory analysis of 31,522 cleaned loan records — who defaults, and why.")
    kpi_row([("Loan records", f"{k['records']:,}", "after cleaning"), ("Default rate", f"{k['default_rate']*100:.1f}%", "1 in 5 loans"),
             ("Average loan", f"${k['avg_loan']:,.0f}", "requested amount"), ("Average rate", f"{k['avg_rate']:.1f}%", "interest rate"),
             ("Median income", f"${k['avg_income']:,.0f}", "annual")])
    st.write("")
    t1, t2, t3 = st.tabs(["Risk drivers", "Distributions", "Data quality"])

    with t1:
        a, b = st.columns(2)
        with a, card("g"):
            st.plotly_chart(_rate_bar(eda["by_grade"], "Default rate by loan grade"), width="stretch", config=CFG)
        with b, card("h"):
            st.plotly_chart(_rate_bar(eda["by_home"], "Default rate by home ownership"), width="stretch", config=CFG)
        a, b = st.columns(2)
        with a, card("i"):
            st.plotly_chart(_rate_bar(eda["by_intent"], "Default rate by loan purpose", h=340, horizontal=True), width="stretch", config=CFG)
        with b, card("j"):
            st.plotly_chart(_rate_bar(eda["by_burden"], "Default rate by loan burden (loan ÷ income)", h=340), width="stretch", config=CFG)
        a, b, c = st.columns(3)
        with a, card("k"):
            st.plotly_chart(_rate_bar(eda["by_prior"], "Prior default on file", h=280), width="stretch", config=CFG)
        with b, card("l"):
            st.plotly_chart(_rate_bar(eda["by_age"], "By age band", h=280), width="stretch", config=CFG)
        with c, card("m"):
            st.plotly_chart(_rate_bar(eda["by_income"], "By income quintile", h=280), width="stretch", config=CFG)
        with card("n"):
            cr = eda["corr"]
            fig = go.Figure(go.Bar(x=[c["value"] for c in cr], y=[NICE[c["name"]] for c in cr], orientation="h",
                                   marker_color=[RED if c["value"] > 0 else GREEN for c in cr],
                                   text=[f"{c['value']:+.2f}" for c in cr], textposition="outside"))
            style(fig, h=320).update_layout(title="Correlation with default", bargap=.35, margin=dict(l=8, r=40, t=44, b=8))
            st.plotly_chart(fig, width="stretch", config=CFG)
            st.caption("Loan-to-income and interest rate show the strongest positive link to default; income and employment length are mildly protective.")

    with t2:
        a, b = st.columns([4, 6])
        with a, card("o"):
            t = eda["target"]
            fig = go.Figure(go.Pie(labels=["Repaid", "Default"], values=[t["repaid"], t["default"]], hole=.68,
                                   marker_colors=[PRIMARY, RED], textinfo="percent", sort=False))
            style(fig, h=300, legend=True).update_layout(title="Target distribution", legend=dict(orientation="h", y=-.05))
            st.plotly_chart(fig, width="stretch", config=CFG)
            st.caption(f"Imbalance of about {t['repaid']/t['default']:.1f} : 1 — handled with class weighting and a tuned decision threshold.")
        with b, card("p"):
            st.plotly_chart(_hist(eda["hist"]["loan_amnt"], "Loan amount ($)"), width="stretch", config=CFG)
        a, b = st.columns(2)
        with a, card("q"):
            st.plotly_chart(_hist(eda["hist"]["loan_int_rate"], "Interest rate (%)", "#7C3AED"), width="stretch", config=CFG)
        with b, card("r"):
            st.plotly_chart(_hist(eda["hist"]["loan_percent_income"], "Loan as % of income", "#0EA5E9"), width="stretch", config=CFG)

    with t3:
        r, o = eda["report"], eda["outliers_raw"]
        a, b = st.columns([6, 5], gap="large")
        with a, card("s"):
            st.markdown("### Cleaning funnel")
            stages = ["Raw dataset", "Duplicates removed", "Invalid values removed", "Missing employment dropped"]
            vals = [r["raw_rows"], r["after_duplicates"], r["after_invalid"], r["clean_rows"]]
            fig = go.Figure(go.Funnel(y=stages, x=vals, textinfo="value", marker=dict(color=[PRIMARY, "#6366F1", "#818CF8", "#A5B4FC"])))
            st.plotly_chart(style(fig, h=300), width="stretch", config=CFG)
        with b, card("t"):
            st.markdown("### Issues found in raw data")
            st.markdown(f"""
- **{o['duplicates']}** duplicate rows
- **{o['missing_emp']}** missing employment length
- **{o['missing_rate']:,}** missing interest rates → filled with the median rate of the same loan grade
- Impossible values: age up to **{o['max_age']}**, employment up to **{o['max_emp']:.0f} yrs**
- Extreme income of **${o['max_income']:,}** → handled with a log transform
""")
