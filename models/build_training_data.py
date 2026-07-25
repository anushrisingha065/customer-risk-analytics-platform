"""
build_training_data.py

Builds the training dataset for the PyGAM model from
the annotated business dataset.
"""

from __future__ import annotations

import json
import pandas as pd

from models.feature_encoder import encode_features
from models.risk_engine import compute_risk


# ==========================================================
# LABEL ENCODING
# ==========================================================

RISK_LABELS = {

    "Low": 0,

    "Medium": 1,

    "High": 2,

    "Critical": 3,

}


# ==========================================================
# BUILD DATASET
# ==========================================================

def build_training_dataset(

    annotated_csv: str,

    output_csv: str,

):

    print("=" * 60)
    print("Building Business Risk Training Dataset")
    print("=" * 60)

    df = pd.read_csv(annotated_csv)

    rows = []

    for _, row in df.iterrows():

        try:

            annotation = json.loads(row["annotation"])

            # ------------------------------------------
            # Encode features
            # ------------------------------------------

            features = encode_features(annotation)

            # ------------------------------------------
            # Compute business risk
            # ------------------------------------------

            risk = compute_risk(annotation)

            features["risk_score"] = risk["risk_score"]

            features["risk_level"] = RISK_LABELS[
                risk["risk_level"]
            ]

            rows.append(features)

        except Exception as e:

            print(f"Skipping row {row.get('id', 'Unknown')} : {e}")

    training_df = pd.DataFrame(rows)

    training_df.to_csv(

        output_csv,

        index=False,

    )

    print()
    print("=" * 60)
    print("Training dataset saved successfully!")
    print("=" * 60)
    print()

    print(training_df.head())

    print()

    print("Shape :", training_df.shape)

    print()

    print("Risk Level Distribution")

    print(training_df["risk_level"].value_counts().sort_index())


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    build_training_dataset(

        annotated_csv="finetuning/datasets/annotated/annotated_business_text.csv",

        output_csv="models/business_risk_training.csv",

    )