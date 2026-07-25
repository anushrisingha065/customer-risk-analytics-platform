import pandas as pd

from finetuning.annotation.annotator import (
    annotate_dataset,
    load_prompt,
)

from finetuning.config import (
    SYSTEM_PROMPT,
    ANNOTATION_PROMPT,
)

# ==========================================================
# LOAD PROMPTS
# ==========================================================

system_prompt = load_prompt(SYSTEM_PROMPT)

annotation_prompt = load_prompt(ANNOTATION_PROMPT)

# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv(
    "finetuning/datasets/merged/merged_business_text.csv"
)
df = df.iloc[19045:].copy()

print(f"Starting from row 19300")
print(f"Remaining samples: {len(df)}")
print(f"First row ID: {df.iloc[0]['id']}")


# ==========================================================
# ANNOTATE
# ==========================================================

annotated = annotate_dataset(

    dataframe=df,

    system_prompt=system_prompt,

    annotation_prompt=annotation_prompt,

    output_path="finetuning/datasets/annotated/annotated_business_text_8.csv",

    failed_path="finetuning/datasets/annotated/failed_annotations_part8.csv",

    save_every=100,

)

print()
print("=" * 60)
print("Annotation Test Completed")
print("=" * 60)
print(annotated.head())