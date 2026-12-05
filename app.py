import streamlit as st
from src.ui.sidebar import render_sidebar
from src.ui.pages import (
    render_home, render_data_explorer, render_experiment_setup,
    render_training, render_comparison, render_export
)

st.set_page_config(
    page_title="ML Lab | Machine Learning Laboratory",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "experiment" not in st.session_state:
    st.session_state.experiment = None
if "results" not in st.session_state:
    st.session_state.results = []

page = render_sidebar()

PAGES = {
    "Home": render_home,
    "Data Explorer": render_data_explorer,
    "Experiment Setup": render_experiment_setup,
    "Model Training": render_training,
    "Model Comparison": render_comparison,
    "Export Center": render_export,
}
PAGES[page]()
