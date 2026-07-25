"""
validator.py

Validation utilities for the ML pipeline.
"""

from __future__ import annotations

import pandas as pd


# ==========================================================
# REQUIRED COLUMNS
# ==========================================================

REQUIRED_COLUMNS = [
    "Last_Support_Ticket",
    "Churn",
]


# ==========================================================
# CHECK REQUIRED COLUMNS
# ==========================================================

def check_required_columns(
    dataframe: pd.DataFrame,
) -> None:
    """
    Ensure all required columns exist.
    """

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing:

        raise ValueError(

            f"Missing required columns: {missing}"

        )


# ==========================================================
# CHECK EMPTY DATAFRAME
# ==========================================================

def check_empty_dataframe(
    dataframe: pd.DataFrame,
) -> None:
    """
    Ensure dataframe is not empty.
    """

    if dataframe.empty:

        raise ValueError(

            "Dataset is empty."

        )


# ==========================================================
# CHECK MISSING VALUES
# ==========================================================

def check_missing_values(
    dataframe: pd.DataFrame,
) -> None:
    """
    Warn if missing values still exist.
    """

    missing = dataframe.isnull().sum()

    remaining = missing[missing > 0]

    if not remaining.empty:

        print()

        print("=" * 60)

        print("WARNING: Missing values remain")

        print()

        print(remaining)

        print("=" * 60)


# ==========================================================
# CHECK DUPLICATES
# ==========================================================

def check_duplicates(
    dataframe: pd.DataFrame,
) -> None:
    """
    Warn if duplicate rows remain.
    """

    duplicates = dataframe.duplicated().sum()

    if duplicates > 0:

        print()

        print("=" * 60)

        print(
            f"WARNING: {duplicates} duplicate rows detected."
        )

        print("=" * 60)


# ==========================================================
# VALIDATE DATASET
# ==========================================================

def validate_dataset(
    dataframe: pd.DataFrame,
) -> None:
    """
    Run all validation checks.
    """

    check_empty_dataframe(
        dataframe
    )

    check_required_columns(
        dataframe
    )

    check_missing_values(
        dataframe
    )

    check_duplicates(
        dataframe
    )

    print()

    print("=" * 60)

    print("Dataset validation completed successfully.")

    print("=" * 60)