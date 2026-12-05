# ML Lab — Interactive Machine Learning Laboratory

A modular Streamlit application for exploring CSV datasets, configuring supervised-learning experiments, training classification and regression models, comparing metrics, and exporting results.

## Current scope

- CSV upload and basic dataset inspection
- Target and feature selection
- Classification and regression workflows
- Multiple Scikit-learn estimators
- Leakage-aware preprocessing inside Scikit-learn pipelines
- Holdout evaluation and model comparison
- Confusion matrices and binary ROC curves
- CSV export of metrics

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Important methodological notes

- The current version uses a single stratified holdout split for classification when possible.
- Preprocessing is fitted only on the training partition because it is part of each model pipeline.
- The current baseline does not yet include cross-validation, hyperparameter search, threshold optimization, or robust handling of high-cardinality categorical columns.
- For multiclass classification, ROC-AUC is not calculated in this initial baseline.
- Do not interpret a holdout score as a final unbiased estimate if it has been repeatedly used to tune the experiment.

## Planned development

1. Data-quality and target diagnostics
2. Configurable cross-validation and repeated evaluation
3. Robust metric selection for binary, multiclass, and regression tasks
4. Hyperparameter tuning and experiment tracking
5. Diagnostic plots and downloadable reports
6. Secure model persistence and reproducibility metadata
7. Automated tests and deployment hardening

## Project structure

```text
ML_Lab/
├── app.py
├── requirements.txt
├── README.md
└── src/
    ├── data/
    ├── experiment/
    ├── models/
    ├── reporting/
    ├── training/
    └── ui/
```
# ML_Lab
# ML_Lab
