"""CreditLens – Explainable Credit Risk Assessment  (entry point)

Run:  streamlit run app.py
"""
import streamlit as st

from core.ui import inject_css
from views import assess, batch, insights, performance, about

st.set_page_config(page_title="CreditLens · Explainable Credit Risk", page_icon="🔍", layout="wide")
inject_css()

pages = [
    st.Page(assess.render, title="Assess", icon=":material/speed:", url_path="assess", default=True),
    st.Page(batch.render, title="Batch Scoring", icon=":material/upload_file:", url_path="batch"),
    st.Page(insights.render, title="Portfolio Insights", icon=":material/insights:", url_path="insights"),
    st.Page(performance.render, title="Model Lab", icon=":material/science:", url_path="model"),
    st.Page(about.render, title="About", icon=":material/info:", url_path="about"),
]
st.navigation(pages, position="top").run()
