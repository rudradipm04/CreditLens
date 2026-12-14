import streamlit as st
from .model import CreditModel


@st.cache_resource(show_spinner="Loading model…")
def get_model() -> CreditModel:
    return CreditModel()
