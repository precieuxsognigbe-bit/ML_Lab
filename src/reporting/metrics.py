def classification_summary(y_true, y_pred):
    from sklearn.metrics import classification_report
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)

def regression_summary(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
