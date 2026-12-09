import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def nrmse(y_test, rmse: float) -> float:
    target_range = np.max(y_test) - np.min(y_test)
    if target_range == 0:
        return np.nan
    return 100 * rmse / target_range


def score(y_test, y_pred) -> dict:
    rmse = root_mean_squared_error(y_test, y_pred)
    return {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": rmse,
        "NRMSE [%]": nrmse(y_test, rmse),
    }


def evaluate_lr_rf(models) -> pd.DataFrame:
    _, _, y_train, y_test = models[0][0]["data"]
    baseline_predictions = np.full(len(y_test), np.mean(y_train))

    rows = [
        {
            "Model": "Mean of training targets",
            **score(y_test, baseline_predictions),
        }
    ]

    for bundle, _, title in models:
        _, X_test, _, y_test = bundle["data"]
        y_pred = bundle["model"].predict(X_test)
        rows.append({"Model": title, **score(y_test, y_pred)})

    results = pd.DataFrame(rows)
    print(results.to_string(index=False, float_format="%.3f"))
    return results