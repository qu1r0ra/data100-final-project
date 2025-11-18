from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class PredictionMetrics:
    imputer_name: str
    data_density: float
    n_masked: int
    accuracy: float
    f1: float
    precision: float
    recall: float
    roc_auc: float | None


def get_prediction_metrics(
    imputer_name: str,
    data_density: float,
    y_true: list[int],
    y_pred: list[int],
    mask_idx: list[bool] | pd.Series,
    y_prob: float | None = None,
) -> PredictionMetrics:
    # Select only masked rows
    mask_idx = list(mask_idx)
    y_true_masked = [yt for yt, m in zip(y_true, mask_idx, strict=True) if m]
    y_pred_masked = [yp for yp, m in zip(y_pred, mask_idx, strict=True) if m]

    if len(y_true_masked) == 0:
        raise ValueError("No masked rows found — something is wrong with mask_idx.")

    return PredictionMetrics(
        imputer_name=imputer_name,
        data_density=data_density,
        n_masked=len(y_true_masked),
        accuracy=float(accuracy_score(y_true_masked, y_pred_masked)),
        precision=float(precision_score(y_true_masked, y_pred_masked)),
        recall=float(recall_score(y_true_masked, y_pred_masked)),
        f1=float(f1_score(y_true_masked, y_pred_masked)),
        roc_auc=(
            float(roc_auc_score(y_true_masked, y_pred_masked))
            if y_prob is not None
            else None
        ),
    )


def print_prediction_metrics(metrics: PredictionMetrics):
    print(
        f"\nImputer '{metrics.imputer_name}' at density {metrics.data_density} "
        f"({metrics.n_masked} masked labels evaluated):\n"
        f"Accuracy  = {metrics.accuracy:.4f}\n"
        f"Precision = {metrics.precision:.4f}\n"
        f"Recall    = {metrics.recall:.4f}\n"
        f"F1        = {metrics.f1:.4f}\n"
        f"ROC-AUC   = {metrics.roc_auc}\n"
    )
