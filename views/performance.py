import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data import get_model
from core.ui import BAND_COLOR, GREEN, INK, PRIMARY, RED, card, hero, kpi_row, style

CFG = {"displaylogo": False, "displayModeBar": False}


def render():
    m = get_model(); M = m.metrics; f = M["final"]
    hero("Model lab", "How well does the model perform?",
         "XGBoost selected after comparing three algorithms. All numbers below are measured on a held-out test set the model never saw during training.")
    kpi_row([("ROC-AUC", f"{f['auc']:.3f}", "ranking quality"), ("Gini", f"{f['gini']:.3f}", "2·AUC − 1"), ("KS statistic", f"{f['ks']:.3f}", "class separation"),
             ("Precision", f"{f['precision']*100:.1f}%", f"at {f['threshold']:.2f} cut-off"), ("Recall", f"{f['recall']*100:.1f}%", "defaults caught"),
             ("F1 score", f"{f['f1']:.3f}", "balance")])
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Model comparison", "Accuracy curves", "Risk bands & calibration", "Explainability"])

    with t1:
        a, b = st.columns([5, 6], gap="large")
        comp = pd.DataFrame(M["comparison"])
        with a, card("c1"):
            fig = go.Figure()
            fig.add_bar(name="Cross-val AUC", x=comp.model, y=comp.cv_auc, marker_color="#A5B4FC", text=comp.cv_auc.round(3), textposition="outside")
            fig.add_bar(name="Test AUC", x=comp.model, y=comp.test_auc, marker_color=PRIMARY, text=comp.test_auc.round(3), textposition="outside")
            style(fig, h=340, legend=True).update_layout(barmode="group", title="ROC-AUC by algorithm", yaxis_range=[0.8, 1], legend=dict(orientation="h", y=-.12))
            st.plotly_chart(fig, width="stretch", config=CFG)
        with b, card("c2"):
            st.markdown("### Scorecard")
            show = comp.rename(columns={"model": "Model", "cv_auc": "CV AUC", "test_auc": "Test AUC", "pr_auc": "PR-AUC", "recall": "Recall", "precision": "Precision", "f1": "F1"})
            st.dataframe(show[["Model", "CV AUC", "Test AUC", "PR-AUC", "Recall", "F1"]].style.format({c: "{:.3f}" for c in show.columns[1:] if c != "cv_std"}),
                         hide_index=True, width="stretch")
            st.caption(f"Split: {M['split']['train']:,} train · {M['split']['val']:,} validation · {M['split']['test']:,} test (stratified). "
                       "Recall and F1 here use a plain 0.5 cut-off so the three models compare like-for-like; the final model’s tuned cut-off gives the headline numbers above. "
                       "Models use class weighting for imbalance.")
            st.markdown("**Tuned XGBoost parameters**")
            st.json(M["best_params"], expanded=False)

    with t2:
        a, b = st.columns(2)
        with a, card("r1"):
            r = M["roc"]
            fig = go.Figure()
            fig.add_scatter(x=r["fpr"], y=r["tpr"], fill="tozeroy", fillcolor="rgba(79,70,229,.12)", line=dict(color=PRIMARY, width=3), name="XGBoost")
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color="#94A3B8", dash="dash"), name="Random")
            style(fig, h=340).update_layout(title=f"ROC curve (AUC {f['auc']:.3f})", xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(fig, width="stretch", config=CFG)
        with b, card("r2"):
            pr = M["pr"]
            fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], fill="tozeroy", fillcolor="rgba(16,185,129,.12)", line=dict(color=GREEN, width=3)))
            style(fig, h=340).update_layout(title=f"Precision–recall curve (AP {f['pr_auc']:.3f})", xaxis_title="Recall", yaxis_title="Precision")
            st.plotly_chart(fig, width="stretch", config=CFG)
        a, b = st.columns([5, 6], gap="large")
        cm = np.array(M["cm"])
        with a, card("r3"):
            fig = go.Figure(go.Heatmap(z=cm, x=["Predicted repay", "Predicted default"], y=["Actually repaid", "Actually defaulted"],
                                       colorscale=[[0, "#EEF2FF"], [1, PRIMARY]], showscale=False, text=cm, texttemplate="%{text:,}",
                                       textfont=dict(size=20, family="Inter")))
            style(fig, h=300).update_layout(title="Confusion matrix (test set)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch", config=CFG)
        with b, card("r4"):
            tn, fp, fn, tp = cm.ravel()
            st.markdown("### Reading the matrix")
            st.markdown(f"""
- **{tp:,}** defaulters correctly flagged, **{fn:,}** missed.
- **{tn:,}** good borrowers correctly approved, only **{fp}** wrongly flagged.
- The decision threshold ({f['threshold']:.2f}) was tuned on a separate validation set to maximise F1. It can be tuned to a lender’s risk appetite: lower it to catch more defaulters, raise it to reject fewer good customers.
""")

    with t3:
        a, b = st.columns(2)
        with a, card("b1"):
            bd = pd.DataFrame(M["bands"])
            fig = go.Figure(go.Bar(x=bd.band, y=bd.default_rate * 100, marker_color=[BAND_COLOR[x] for x in bd.band],
                                   text=[f"{v*100:.1f}%" for v in bd.default_rate], textposition="outside", customdata=bd.n,
                                   hovertemplate="%{customdata:,} applicants<extra></extra>"))
            style(fig, h=340).update_layout(title="Actual default rate in each risk band", yaxis_title="% who defaulted", bargap=.35, margin=dict(l=8, r=8, t=44, b=8))
            st.plotly_chart(fig, width="stretch", config=CFG)
            st.caption("Risk bands rank applicants cleanly — the higher the band, the higher the real default rate.")
        with b, card("b2"):
            c = M["calibration"]
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color="#94A3B8", dash="dash"), name="Perfect")
            fig.add_scatter(x=c["pred"], y=c["obs"], mode="lines+markers", line=dict(color=PRIMARY, width=3), marker=dict(size=9), name="Model")
            style(fig, h=340, legend=True).update_layout(title=f"Calibration (Brier score {f['brier']:.3f})", xaxis_title="Predicted probability", yaxis_title="Observed default rate", legend=dict(orientation="h", y=-.15))
            st.plotly_chart(fig, width="stretch", config=CFG)
            st.caption("Predicted probabilities track real outcomes, so a “30% risk” really means roughly 3 in 10.")

    with t4:
        a, b = st.columns([6, 5], gap="large")
        imp = pd.DataFrame(M["importance"]).iloc[::-1]
        with a, card("e1"):
            fig = go.Figure(go.Bar(x=imp.value, y=imp.label, orientation="h", marker_color=PRIMARY))
            style(fig, h=430).update_layout(title="Global feature importance (mean |SHAP|)", bargap=.3)
            st.plotly_chart(fig, width="stretch", config=CFG)
        with b, card("e2"):
            st.markdown("### Why explainability matters")
            st.markdown("""
Lenders cannot simply say *“the algorithm said no.”* Regulation and fairness require a reason.

CreditLens uses **TreeSHAP** to split every prediction into per-feature contributions that add up exactly to the model’s output.

- **Globally** (left): which factors matter most across all applicants.
- **Locally** (*Assess* page): why *this* applicant got *this* score.

This turns a black-box ensemble into a decision a human can audit.
""")
