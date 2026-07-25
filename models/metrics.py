"""
metrics.py

Common evaluation metrics used across all models.
"""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# ==========================================================
# CLASSIFICATION METRICS
# ==========================================================

def classification_metrics(
    y_true,
    y_pred,
    y_prob=None,
):
    """
    Compute common classification metrics.
    """

    metrics = {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred,
            ),

        "precision":
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            ),

        "recall":
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            ),

        "f1":
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            ),

    }

    if y_prob is not None:

        try:

            metrics["roc_auc"] = roc_auc_score(

                y_true,

                y_prob,

                multi_class="ovr",

            )

        except Exception:

            pass

    return metrics


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

def get_confusion_matrix(
    y_true,
    y_pred,
):

    return confusion_matrix(
        y_true,
        y_pred,
    )


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

def get_classification_report(
    y_true,
    y_pred,
):

    return classification_report(
        y_true,
        y_pred,
        zero_division=0,
    )


# ==========================================================
# PRINT METRICS
# ==========================================================

def print_metrics(
    metrics: dict,
):

    print("=" * 60)

    print("Model Evaluation")

    print("=" * 60)

    for key, value in metrics.items():

        print(f"{key:<15}: {value:.4f}")

    print("=" * 60)