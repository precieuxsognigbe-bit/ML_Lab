
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
)

from src.models.registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)
from src.training.preprocessing import build_preprocessor


def run_experiment(df, config):

    # 1. Validate the experiment configuration
    if config.target not in df.columns:
        raise ValueError("Target column not found.")

    if not config.features:
        raise ValueError("Select at least one feature.")

    if config.target in config.features:
        raise ValueError("The target cannot also be a feature.")

    # 2. Handle missing target values
    original_rows = len(df)

    clean_df = df.loc[df[config.target].notna()].copy()

    excluded_rows = original_rows - len(clean_df)

    if clean_df.empty:
        raise ValueError("No valid observations remain.")

    X = clean_df[config.features].copy()
    y = clean_df[config.target].copy()

    # 3. Prepare train/test split
    if config.problem_type == "classification":

        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

        if class_counts.min() < 2:
            raise ValueError(
                "Each class needs at least two observations "
                "for stratified splitting."
            )

        stratify = y

    else:
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify,
    )

    # 4. Select model registry
    registry = (
        CLASSIFICATION_MODELS
        if config.problem_type == "classification"
        else REGRESSION_MODELS
    )

    results = []

    # 5. Train and evaluate each model
    for name in config.models:

        if name not in registry:
            raise ValueError(f"Unknown model: {name}")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", registry[name]),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        result = {
            "model_name": name,
            "metrics": {},
            "pipeline": pipeline,
            "confusion_matrix": None,
            "roc_curve": None,
            "rows_excluded_missing_target": excluded_rows,
        }

        # Classification metrics
        if config.problem_type == "classification":

            classes = list(pipeline.named_steps["model"].classes_)

            average = (
                "binary" if len(classes) == 2 else "weighted"
            )

            metric_options = {
                "average": average,
                "zero_division": 0,
            }

            if average == "binary":
                positive_label = classes[-1]

                result["metrics"] = {
                    "accuracy": float(
                        accuracy_score(y_test, predictions)
                    ),
                    "precision": float(
                        precision_score(
                            y_test, predictions,
                            pos_label=positive_label,
                            zero_division=0
                        )
                    ),
                    "recall": float(
                        recall_score(
                            y_test, predictions,
                            pos_label=positive_label,
                            zero_division=0
                        )
                    ),
                    "f1": float(
                        f1_score(
                            y_test, predictions,
                            pos_label=positive_label,
                            zero_division=0
                        )
                    ),
                    "positive_class": str(positive_label),
                }

            else:
                result["metrics"] = {
                    "accuracy": float(
                        accuracy_score(y_test, predictions)
                    ),
                    "precision": float(
                        precision_score(
                            y_test, predictions,
                            **metric_options
                        )
                    ),
                    "recall": float(
                        recall_score(
                            y_test, predictions,
                            **metric_options
                        )
                    ),
                    "f1": float(
                        f1_score(
                            y_test, predictions,
                            **metric_options
                        )
                    ),
                }

            result["confusion_matrix"] = (
                confusion_matrix(y_test, predictions).tolist()
            )

            # Binary classification: ROC and PR metrics
            if len(classes) == 2 and hasattr(
                pipeline, "predict_proba"
            ):

                positive_label = classes[-1]

                probabilities = pipeline.predict_proba(X_test)[
                    :, classes.index(positive_label)
                ]

                y_binary = (
                    y_test == positive_label
                ).astype(int)

                result["metrics"]["roc_auc"] = float(
                    roc_auc_score(y_binary, probabilities)
                )

                result["metrics"]["average_precision"] = float(
                    average_precision_score(
                        y_binary, probabilities
                    )
                )

                fpr, tpr, thresholds = roc_curve(
                    y_binary, probabilities
                )

                result["roc_curve"] = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                    "thresholds": thresholds.tolist(),
                }

        # Regression metrics
        else:

            mse = mean_squared_error(y_test, predictions)

            result["metrics"] = {
                "mae": float(
                    mean_absolute_error(y_test, predictions)
                ),
                "mse": float(mse),
                "rmse": float(np.sqrt(mse)),
                "r2": float(
                    r2_score(y_test, predictions)
                ),
            }

        results.append(result)

    return results
