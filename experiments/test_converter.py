"""
test_converter.py

Test the conversion of annotated data into
instruction-tuning JSONL format.
"""

from pathlib import Path

import pandas as pd

from finetuning.annotation.converter import (
    convert_dataset,
    save_jsonl,
)


# ==========================================================
# PATHS
# ==========================================================

ANNOTATED_DATASET = Path(
    "finetuning/datasets/annotated/annotated_business_text.csv"
)

OUTPUT_DATASET = Path(
    "finetuning/datasets/instruction/insightiq_instruction_dataset.jsonl"
)


# ==========================================================
# LOAD DATA
# ==========================================================

if not ANNOTATED_DATASET.exists():

    raise FileNotFoundError(
        f"Annotated dataset not found:\n{ANNOTATED_DATASET}"
    )

print("=" * 70)
print("Loading Annotated Dataset")
print("=" * 70)

df = pd.read_csv(ANNOTATED_DATASET)

print(f"Samples: {len(df)}")
print()


# ==========================================================
# CONVERT
# ==========================================================

print("=" * 70)
print("Converting to Instruction Dataset")
print("=" * 70)

instruction_dataset = convert_dataset(df)


# ==========================================================
# SAVE
# ==========================================================

save_jsonl(
    instruction_dataset,
    OUTPUT_DATASET,
)

print("=" * 70)
print("Conversion Completed Successfully")
print("=" * 70)

print(f"Saved to:\n{OUTPUT_DATASET}")
print()
print(f"Total Samples: {len(instruction_dataset)}")