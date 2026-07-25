"""
annotator.py

Generates business annotations using the base Qwen model.

Features
--------
✓ Automatic resume
✓ Periodic checkpoint saving
✓ Retry failed generations
✓ Validation before saving
✓ Failed sample logging
✓ Progress reporting
"""

from __future__ import annotations

import json
import re
import time
import pandas as pd

from pathlib import Path

from qwen.generator import generate
from finetuning.annotation.validator import validate


# ==========================================================
# CLEAN RESPONSE
# ==========================================================

def clean_response(text: str) -> str:
    """
    Remove markdown code fences.
    """

    text = text.strip()

    text = re.sub(r"^```json\s*", "", text)

    text = re.sub(r"^```\s*", "", text)

    text = re.sub(r"\s*```$", "", text)

    return text.strip()


# ==========================================================
# LOAD PROMPTS
# ==========================================================

def load_prompt(path):

    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return f.read().strip()


# ==========================================================
# ANNOTATE SINGLE TEXT
# ==========================================================

def annotate_text(

    text: str,

    system_prompt: str,

    annotation_prompt: str,

):

    user_prompt = f"""
{annotation_prompt}

Customer Text
-------------
{text}
"""

    response = generate(

        system_prompt=system_prompt,

        user_prompt=user_prompt,

    )

    return clean_response(response.text)


# ==========================================================
# SAVE
# ==========================================================

def save_annotations(

    dataframe,

    path,

):

    path = Path(path)

    path.parent.mkdir(

        parents=True,

        exist_ok=True,

    )

    dataframe.to_csv(

        path,

        index=False,

    )


# ==========================================================
# ANNOTATE DATASET
# ==========================================================

def annotate_dataset(

    dataframe: pd.DataFrame,

    system_prompt: str,

    annotation_prompt: str,

    output_path,

    failed_path=None,

    save_every=200,

    max_retries=2,

):

    output_path = Path(output_path)

    if failed_path is None:

        failed_path = output_path.parent / "failed_annotations.csv"

    failed_path = Path(failed_path)

    # ======================================================
    # Resume
    # ======================================================

    if output_path.exists():

        annotated_df = pd.read_csv(output_path)

        processed_ids = set(annotated_df["id"])

        outputs = annotated_df.to_dict("records")

        print(f"Resuming from {len(outputs)} completed samples.")

    else:

        outputs = []

        processed_ids = set()

    failures = []

    total = len(dataframe)

    completed = len(outputs)

    start = time.time()

    # ======================================================
    # Annotation Loop
    # ======================================================

    for _, row in dataframe.iterrows():

        if row["id"] in processed_ids:

            continue

        success = False

        for attempt in range(max_retries + 1):

            try:

                response = annotate_text(

                    row["text"],

                    system_prompt,

                    annotation_prompt,

                )

                valid, annotation, error = validate(response)

                if not valid:

                    failures.append({

                        "id": row["id"],

                        "text": row["text"],

                        "title": row.get("title"),

                        "label": row.get("label"),

                        "source": row["source"],

                        "response": response,

                        "error": error,

                    })

                    print(

                        f"Validation failed for id={row['id']} : {error}"

                    )

                    success = True

                    break

                outputs.append({

                    "id": row["id"],

                    "text": row["text"],

                    "title": row.get("title"),

                    "label": row.get("label"),

                    "source": row["source"],

                    "annotation": json.dumps(

                        annotation,

                        ensure_ascii=False,

                        indent=2,

                    ),

                })

                completed += 1

                success = True

                break

            except Exception as e:

                print(

                    f"Retry {attempt+1}/{max_retries} "

                    f"for id={row['id']}"

                )

                last_error = str(e)

                time.sleep(2)

        if not success:

            failures.append({

                "id": row["id"],

                "text": row["text"],

                "title": row.get("title"),

                "label": row.get("label"),

                "source": row["source"],

                "response": "",

                "error": last_error,

            })

            continue

        # ==================================================
        # Checkpoint
        # ==================================================

        if completed % save_every == 0:

            save_annotations(

                pd.DataFrame(outputs),

                output_path,

            )

            if failures:

                pd.DataFrame(

                    failures

                ).to_csv(

                    failed_path,

                    index=False,

                )

            elapsed = (

                time.time()

                - start

            )

            print(

                f"[{completed}/{total}] "

                f"Saved | "

                f"Failures: {len(failures)} | "

                f"Elapsed: {elapsed/60:.1f} min"

            )

    # ======================================================
    # Final Save
    # ======================================================

    final_df = pd.DataFrame(outputs)

    save_annotations(

        final_df,

        output_path,

    )

    if failures:

        pd.DataFrame(

            failures

        ).to_csv(

            failed_path,

            index=False,

        )

    print()

    print("=" * 60)

    print("Annotation Completed")

    print("=" * 60)

    print(f"Total Samples : {total}")

    print(f"Successful    : {len(final_df)}")

    print(f"Failed        : {len(failures)}")

    if failures:

        print(f"Failed file   : {failed_path}")

    print("=" * 60)

    return final_df