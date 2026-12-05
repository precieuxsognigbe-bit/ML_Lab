import streamlit as st

def render_sidebar():
    st.sidebar.title("🧪 ML Lab")
    st.sidebar.caption("Your Interactive Machine Learning Laboratory")
    return st.sidebar.radio(
        "Navigation",
        ["Home", "Data Explorer", "Experiment Setup",
         "Model Training", "Model Comparison", "Export Center"],
    )
