import math
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class PredictionMetrics:
    imputer_name: str
    condition: str
    data_density: float
    n_masked: int
    mae: float
    rmse: float
    r2: float


def get_prediction_metrics(
    imputer_name: str,
    condition: str,
    data_density: float,
    y_true: list[float],
    y_pred: list[float],
    mask_idx: list[bool] | pd.Series,
) -> PredictionMetrics:
    """
    Compute regression metrics for continuous watch_ratio imputations.
    """

    mask_idx = list(mask_idx)

    y_true_masked = [yt for yt, m in zip(y_true, mask_idx, strict=True) if m]
    y_pred_masked = [yp for yp, m in zip(y_pred, mask_idx, strict=True) if m]

    if len(y_true_masked) == 0:
        raise ValueError("mask_idx has no masked entries; check data alignment.")

    mae = float(mean_absolute_error(y_true_masked, y_pred_masked))
    rmse = float(math.sqrt(mean_squared_error(y_true_masked, y_pred_masked)))
    r2 = float(r2_score(y_true_masked, y_pred_masked))

    return PredictionMetrics(
        imputer_name=imputer_name,
        condition=condition,
        data_density=data_density,
        n_masked=len(y_true_masked),
        mae=mae,
        rmse=rmse,
        r2=r2,
    )


def print_prediction_metrics(metrics: PredictionMetrics):
    print(
        f"\nImputer '{metrics.imputer_name}' at density {metrics.data_density} "
        f"({metrics.n_masked} masked rows evaluated):\n"
        f"MAE   = {metrics.mae:.6f}\n"
        f"RMSE  = {metrics.rmse:.6f}\n"
        f"R²    = {metrics.r2:.6f}\n"
    )
