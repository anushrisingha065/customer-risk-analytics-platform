"""
converter.py

Convert validated annotations into instruction-tuning JSONL format.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .validator import validate


# ==========================================================
# BUILD INSTRUCTION
# ==========================================================

def build_instruction():

    return (
        "You are InsightIQ, an expert Business Intelligence Analyst "
        "specializing in SaaS products and digital platforms.\n\n"
        "Analyze the customer text and generate:\n"
        "1. Executive Summary\n"
        "2. Recommended Action\n"
        "3. Structured Business Feature Vector\n\n"
        "Return ONLY valid JSON."
    )


# ==========================================================
# CONVERT DATASET
# ==========================================================

def convert_dataset(
    dataframe: pd.DataFrame,
):

    converted = []

    skipped = []

    instruction = build_instruction()

    total = len(dataframe)

    print()
    print("=" * 70)
    print("Validating Annotations")
    print("=" * 70)

    for _, row in dataframe.iterrows():

        success, annotation, error = validate(
            row["annotation"]
        )

        if not success:

            skipped.append({

                "id": row.get("id"),

                "text": row.get("text"),

                "error": error,

            })

            print(
                f"[SKIPPED] "
                f"ID={row.get('id')} "
                f"Reason: {error}"
            )

            continue

        converted.append(

            {

                "instruction": instruction,

                "input": row["text"],

                "output": annotation,

            }

        )

    print()

    print("=" * 70)
    print("Instruction Dataset Conversion")
    print("=" * 70)
    print(f"Total Samples     : {total}")
    print(f"Converted Samples : {len(converted)}")
    print(f"Skipped Samples   : {len(skipped)}")
    print("=" * 70)

    return converted, pd.DataFrame(skipped)


# ==========================================================
# SAVE JSONL
# ==========================================================

def save_jsonl(

    dataset,

    output_path,

):

    output_path = Path(output_path)

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    with output_path.open(

        "w",

        encoding="utf-8",

    ) as f:

        for sample in dataset:

            f.write(

                json.dumps(

                    sample,

                    ensure_ascii=False,

                )

                + "\n"

            )

    print()

    print("=" * 70)
    print("Instruction Dataset Saved")
    print("=" * 70)
    print(output_path)
    print()


# ==========================================================
# SAVE FAILED SAMPLES
# ==========================================================

def save_failed_samples(

    skipped_df,

    output_path,

):

    if skipped_df.empty:

        return

    output_path = Path(output_path)

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    skipped_df.to_csv(

        output_path,

        index=False,

    )

    print()

    print("=" * 70)
    print("Failed Samples Saved")
    print("=" * 70)
    print(output_path)
    print()


# ==========================================================
# COMPLETE PIPELINE
# ==========================================================

def convert_and_save(

    dataframe,

    output_path,

    failed_output_path=None,

):

    dataset, skipped_df = convert_dataset(

        dataframe,

    )

    save_jsonl(

        dataset,

        output_path,

    )

    if failed_output_path is not None:

        save_failed_samples(

            skipped_df,

            failed_output_path,

        )

    return dataset, skipped_df