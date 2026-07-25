"""
cleaner.py

Cleaning utilities for the ML pipeline.
"""

from __future__ import annotations

import pandas as pd


# ==========================================================
# DROP UNUSED COLUMNS
# ==========================================================

def drop_unused_columns(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """
    Remove unnecessary columns if they exist.
    """

    dataframe = dataframe.copy()

    existing = [
        column
        for column in columns
        if column in dataframe.columns
    ]

    return dataframe.drop(
        columns=existing
    )


# ==========================================================
# REMOVE DUPLICATES
# ==========================================================

def remove_duplicates(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    return dataframe.drop_duplicates()


# ==========================================================
# FILL MISSING VALUES
# ==========================================================

def fill_missing_values(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    dataframe = dataframe.copy()

    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns

    categorical_columns = dataframe.select_dtypes(
        exclude="number"
    ).columns

    for column in numeric_columns:

        dataframe[column] = dataframe[column].fillna(
            dataframe[column].median()
        )

    for column in categorical_columns:

        dataframe[column] = dataframe[column].fillna(
            "Unknown"
        )

    return dataframe


# ==========================================================
# CLEAN DATASET
# ==========================================================

def clean_dataset(
    dataframe: pd.DataFrame,
    drop_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Complete cleaning pipeline.
    """

    dataframe = dataframe.copy()

    if drop_columns:

        dataframe = drop_unused_columns(
            dataframe,
            drop_columns,
        )

    dataframe = remove_duplicates(
        dataframe
    )

    dataframe = fill_missing_values(
        dataframe
    )

    return dataframe