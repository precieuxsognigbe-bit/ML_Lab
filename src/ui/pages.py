import streamlit as st
import pandas as pd
from src.data.validation import inspect_dataframe
from src.experiment.config import ExperimentConfig
from src.models.registry import CLASSIFICATION_MODELS, REGRESSION_MODELS
from src.training.engine import run_experiment
from src.reporting.metrics import classification_summary, regression_summary
from src.reporting.export import results_to_csv

def render_home():
    st.title("🧪 ML Lab")
    st.subheader("Interactive Machine Learning Laboratory")
    st.write(
        "Import a dataset, configure an experiment, train multiple models, "
        "compare their performance, and export your findings."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Problem types", "2", "Classification & Regression")
    c2.metric("Model families", str(len(CLASSIFICATION_MODELS) + len(REGRESSION_MODELS)))
    c3.metric("Workflow", "End-to-end")
    st.info("Start in **Data Explorer** to upload a CSV dataset.")

def render_data_explorer():
    st.title("01 · Data Explorer")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.session_state.dataset = df
            st.success(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns.")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")
    df = st.session_state.dataset
    if df is not None:
        report = inspect_dataframe(df)
        st.subheader("Preview")
        st.dataframe(df.head(20), use_container_width=True)
        a, b, c = st.columns(3)
        a.metric("Rows", f"{report['rows']:,}")
        b.metric("Columns", report["columns"])
        c.metric("Missing cells", f"{report['missing_cells']:,}")
        with st.expander("Column types and missingness", expanded=True):
            st.dataframe(report["column_report"], use_container_width=True)
        with st.expander("Descriptive statistics"):
            st.dataframe(df.describe(include="all").T, use_container_width=True)

def render_experiment_setup():
    st.title("02 · Experiment Setup")
    df = st.session_state.dataset
    if df is None:
        st.warning("Upload a dataset first.")
        return
    target = st.selectbox("Target variable", list(df.columns))
    problem = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
    features = [c for c in df.columns if c != target]
    selected = st.multiselect("Feature variables", features, default=features)
    test_size = st.slider("Test-set proportion", 0.10, 0.40, 0.20, 0.05)
    random_state = st.number_input("Random seed", min_value=0, value=42, step=1)
    model_names = list(CLASSIFICATION_MODELS if problem == "Classification" else REGRESSION_MODELS)
    models = st.multiselect("Models to compare", model_names, default=model_names[:3])
    if st.button("Save experiment configuration", type="primary"):
        if not selected:
            st.error("Select at least one feature.")
        elif not models:
            st.error("Select at least one model.")
        else:
            st.session_state.experiment = ExperimentConfig(
                target=target, features=selected, problem_type=problem.lower(),
                test_size=float(test_size), random_state=int(random_state),
                models=models,
            )
            st.success("Experiment configuration saved.")


def render_training():
    st.title("03 · Model Training")

    cfg = st.session_state.experiment
    df = st.session_state.dataset

    if df is None or cfg is None:
        st.warning(
            "Load data and save an experiment configuration first."
        )
        return

    missing_target = int(df[cfg.target].isna().sum())

    st.write(
        f"Training **{len(cfg.models)}** models "
        f"for **{cfg.problem_type}**."
    )

    if missing_target > 0:

        st.warning(
            f"The target contains {missing_target} missing values."
        )

        confirmed = st.checkbox(
            f"Exclude {missing_target} rows with missing targets"
        )

        if not confirmed:
            st.info(
                "Confirm the exclusion before training."
            )
            return

    if st.button("Run experiment", type="primary"):

        with st.spinner("Training models..."):

            try:
                results = run_experiment(df, cfg)

                st.session_state.results = results

                st.success(
                    f"Completed {len(results)} model runs."
                )

                if missing_target:
                    st.info(
                        f"{missing_target} observations with "
                        "missing targets were excluded."
                    )

            except Exception as exc:
                st.exception(exc)


def render_comparison():
    st.title("04 · Model Comparison")
    results = st.session_state.results
    if not results:
        st.info("Run an experiment to see model comparisons.")
        return
    table = pd.DataFrame([r["metrics"] | {"model": r["model_name"]} for r in results])
    st.dataframe(table.set_index("model"), use_container_width=True)
    metric = "roc_auc" if "roc_auc" in table.columns else (
        "f1" if "f1" in table.columns else "r2"
    )
    if metric in table.columns:
        st.subheader(f"Models ranked by {metric}")
        st.bar_chart(table.set_index("model")[metric])
    for result in results:
        with st.expander(result["model_name"]):
            st.json(result["metrics"])
            if result.get("confusion_matrix") is not None:
                st.write("Confusion matrix")
                st.dataframe(pd.DataFrame(result["confusion_matrix"]))
            if result.get("roc_curve") is not None:
                import plotly.graph_objects as go
                curve = result["roc_curve"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines",
                                         name=f"ROC AUC = {result['metrics'].get('roc_auc', float('nan')):.3f}"))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                         line={"dash": "dash"}, name="Chance"))
                fig.update_layout(xaxis_title="False Positive Rate",
                                  yaxis_title="True Positive Rate",
                                  height=420)
                st.plotly_chart(fig, use_container_width=True)

def render_export():
    st.title("05 · Export Center")
    results = st.session_state.results
    if not results:
        st.info("There are no experiment results to export yet.")
        return
    csv_bytes = results_to_csv(results)
    st.download_button("Download metrics (CSV)", csv_bytes,
                       file_name="ml_lab_metrics.csv", mime="text/csv")
    st.caption("Model artifact export will be enabled after the persistence and security review.")
