# NOTE: This has been set aside given our switch to predicting watch_ratio (continuous) instead of like (binarized; derived).

from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


@dataclass
class PredictionMetrics:
    imputer_name: str
    data_density: float
    n_masked: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]


def get_prediction_metrics(
    imputer_name: str,
    data_density: float,
    y_true: List[int],
    y_pred: List[float],
    mask_idx: List[bool] | pd.Series,
    y_prob: Optional[List[float]] = None,
) -> PredictionMetrics:
    """
    Compute evaluation metrics for imputations.

    Supports:
    - Binary imputers (simple, RF)
    - Continuous imputers (ridge)
    - Proper AUC from probability scores
    """

    # Convert mask to list for zipping reliability
    mask_idx = list(mask_idx)

    # Mask true labels
    y_true_masked = [yt for yt, m in zip(y_true, mask_idx, strict=True) if m]

    # Mask predictions (continuous OR binary)
    y_pred_masked = [yp for yp, m in zip(y_pred, mask_idx, strict=True) if m]

    # Mask probabilities if provided (ridge outputs)
    if y_prob is not None:
        y_prob_masked = [p for p, m in zip(y_prob, mask_idx, strict=True) if m]
    else:
        y_prob_masked = None

    if len(y_true_masked) == 0:
        raise ValueError(
            "No masked rows found — mask_idx is incorrect or mismatched.\n"
            "Check that mask_idx was saved and loaded using the same row order."
        )

    # Handle continuous imputations (ridge MICE)
    # Threshold at 0.5 to produce binary predictions
    if imputer_name == "mice_ridge":
        y_pred_binary = [1 if p > 0.5 else 0 for p in y_pred_masked]
    else:
        # Ensure integer for other imputers
        y_pred_binary = [int(p) for p in y_pred_masked]

    # Metrics
    accuracy = float(accuracy_score(y_true_masked, y_pred_binary))
    precision = float(precision_score(y_true_masked, y_pred_binary, zero_division=0))
    recall = float(recall_score(y_true_masked, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_true_masked, y_pred_binary, zero_division=0))

    # AUC only when we have probability scores
    if y_prob_masked is not None:
        try:
            roc_auc = float(roc_auc_score(y_true_masked, y_prob_masked))
        except ValueError:
            # Occurs when only one class exists in y_true
            roc_auc = None
    else:
        roc_auc = None

    return PredictionMetrics(
        imputer_name=imputer_name,
        data_density=data_density,
        n_masked=len(y_true_masked),
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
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
