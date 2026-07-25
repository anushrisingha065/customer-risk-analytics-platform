"""
pipeline.py

Complete feature engineering pipeline.
"""

from __future__ import annotations

import pandas as pd

from qwen import extract_customer_insight

from .cleaner import clean_dataset
from .validator import validate_dataset
from .merger import merge_dataframe


# ==========================================================
# GENERATE QWEN FEATURES
# ==========================================================

def generate_qwen_features(
    dataframe: pd.DataFrame,
    text_column: str = "Last_Support_Ticket",
    source: str = "support",
) -> list:
    """
    Generate Qwen semantic features for every row.
    """

    qwen_outputs = []

    failed_samples = []

    print("=" * 70)
    print("Generating Qwen semantic features...")
    print("=" * 70)

    for idx, row in dataframe.iterrows():

        print(f"[{idx + 1}/{len(dataframe)}]")

        try:

            result = extract_customer_insight(
                text=row[text_column],
                source=source,
            )

            qwen_outputs.append(result)

        except Exception as e:

            print()
            print("=" * 70)
            print(f"FAILED SAMPLE {idx}")
            print(e)
            print("=" * 70)

            failed_samples.append(idx)

            qwen_outputs.append(None)

    print()

    print("=" * 70)
    print(f"Finished. Failed Samples: {len(failed_samples)}")
    print("=" * 70)

    return qwen_outputs


# ==========================================================
# REMOVE FAILED ROWS
# ==========================================================

def remove_failed_rows(
    dataframe: pd.DataFrame,
    qwen_outputs: list,
):
    """
    Remove rows where Qwen extraction failed.
    """

    valid_rows = []

    valid_outputs = []

    for (_, row), output in zip(
        dataframe.iterrows(),
        qwen_outputs,
    ):

        if output is None:
            continue

        valid_rows.append(row)

        valid_outputs.append(output)

    cleaned_dataframe = pd.DataFrame(valid_rows).reset_index(drop=True)

    return cleaned_dataframe, valid_outputs


# ==========================================================
# COMPLETE FEATURE PIPELINE
# ==========================================================

def build_feature_dataset(
    dataframe: pd.DataFrame,
    text_column: str = "Last_Support_Ticket",
    source: str = "support",
    drop_columns: list[str] | None = None,
):
    """
    Complete feature engineering pipeline.
    """

    print("=" * 70)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 70)

    # ---------------------------------------
    # Cleaning
    # ---------------------------------------

    dataframe = clean_dataset(
        dataframe,
        drop_columns=drop_columns,
    )

    # ---------------------------------------
    # Validation
    # ---------------------------------------

    validate_dataset(
        dataframe
    )

    # ---------------------------------------
    # Qwen
    # ---------------------------------------

    qwen_outputs = generate_qwen_features(
        dataframe,
        text_column=text_column,
        source=source,
    )

    # ---------------------------------------
    # Remove Failed Samples
    # ---------------------------------------

    dataframe, qwen_outputs = remove_failed_rows(
        dataframe,
        qwen_outputs,
    )

    # ---------------------------------------
    # Merge
    # ---------------------------------------

    merged_dataframe = merge_dataframe(
        dataframe,
        qwen_outputs,
    )

    print()

    print("=" * 70)
    print("Feature engineering completed successfully.")
    print("=" * 70)

    TEXT_COLUMNS = [
    "Last_Support_Ticket",
]

    merged_dataframe = merged_dataframe.drop(
    columns=TEXT_COLUMNS,
    errors="ignore",
)

    return merged_dataframe