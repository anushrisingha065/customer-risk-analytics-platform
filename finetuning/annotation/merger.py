"""
merger.py

Merge heterogeneous business text datasets into a unified format
for the InsightIQ annotation pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# ==========================================================
# MERGE DATASETS
# ==========================================================

def merge_datasets(
    datasets: list[dict],
) -> pd.DataFrame:
    """
    Parameters
    ----------
    datasets : list of dictionaries

    Example
    -------
    {
        "path": "...",

        "text": "...",

        "title": "...",

        "label": "...",

        "source": "amazon"
    }
    """

    merged = []

    for config in datasets:

        path = config["path"]

        df = pd.read_csv(path)

        # ------------------------------
        # Required
        # ------------------------------

        text_column = config["text"]

        if text_column not in df.columns:

            raise ValueError(

                f"""

Column '{text_column}' not found.

Dataset:

{path}

Available Columns:

{list(df.columns)}

"""

            )

        # ------------------------------
        # Optional
        # ------------------------------

        title_column = config.get("title")

        label_column = config.get("label")

        source = config.get(
            "source",
            Path(path).stem,
        )

        temp = pd.DataFrame({

            "text":

                df[text_column].astype(str),

            "title":

                df[title_column].astype(str)
                if title_column in df.columns
                else None,

            "label":

                df[label_column]
                if label_column in df.columns
                else None,

            "source":

                source,

        })

        merged.append(temp)

    merged_df = pd.concat(

        merged,

        ignore_index=True,

    )

    merged_df = merged_df.drop_duplicates()

    merged_df = merged_df.reset_index(
        drop=True
    )

    merged_df.insert(

        0,

        "id",

        range(
            1,
            len(merged_df) + 1,
        ),
    )

    return merged_df


# ==========================================================
# SAVE
# ==========================================================

def save_dataset(
    dataframe: pd.DataFrame,
    output_path: str,
):

    Path(output_path).parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    dataframe.to_csv(

        output_path,

        index=False,

    )

    print()

    print("=" * 70)

    print("Merged Dataset Saved")

    print("=" * 70)

    print(output_path)

    print()

    print(dataframe.shape)

    print()