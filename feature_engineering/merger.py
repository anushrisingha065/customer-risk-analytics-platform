"""
merger.py

Merge original SaaS features with
Qwen semantic features.
"""

from __future__ import annotations

import pandas as pd

from qwen.schemas import QwenLayerOutput


# ==========================================================
# CONSTANTS
# ==========================================================

QWEN_PREFIX = "qwen_"


# ==========================================================
# PRIVATE HELPERS
# ==========================================================

def _prefix_qwen_features(
    feature_vector: dict,
) -> dict:
    """
    Prefix every Qwen feature to avoid
    collisions with dataset columns.
    """

    return {

        f"{QWEN_PREFIX}{key}": value

        for key, value in feature_vector.items()

    }


def _check_feature_collision(
    row: dict,
    qwen_features: dict,
) -> None:
    """
    Ensure Qwen features do not overwrite
    original dataset columns.
    """

    collisions = set(row.keys()) & set(qwen_features.keys())

    if collisions:

        raise ValueError(

            f"Feature name collision detected: {collisions}"

        )


# ==========================================================
# MERGE SINGLE ROW
# ==========================================================

def merge_row(
    row: pd.Series,
    qwen_output: QwenLayerOutput,
) -> dict:
    """
    Merge one dataset row with one
    Qwen output.
    """

    merged = row.to_dict().copy()

    qwen_features = _prefix_qwen_features(

        qwen_output.encoded_features.feature_vector

    )

    _check_feature_collision(

        merged,

        qwen_features,

    )

    merged.update(

        qwen_features

    )

    return merged


# ==========================================================
# MERGE ENTIRE DATAFRAME
# ==========================================================

def merge_dataframe(
    dataframe: pd.DataFrame,
    qwen_outputs: list[QwenLayerOutput],
) -> pd.DataFrame:
    """
    Merge a dataframe with Qwen outputs.
    """

    if len(dataframe) != len(qwen_outputs):

        raise ValueError(

            "Dataframe rows and Qwen outputs must have the same length."

        )

    merged_rows = []

    for (_, row), qwen_output in zip(

        dataframe.iterrows(),

        qwen_outputs,

    ):

        merged_rows.append(

            merge_row(

                row,

                qwen_output,

            )

        )

    merged_df = pd.DataFrame(

        merged_rows

    )

    return merged_df