"""
train.py

Entry point for InsightIQ LoRA fine-tuning.
"""

from __future__ import annotations

from finetuning import config

from finetuning.training.dataset import (

    load_tokenizer,

    load_instruction_dataset,

)

from finetuning.training.trainer import (

    build_trainer,

)


# ==========================================================
# TRAIN
# ==========================================================

def train(resume_from_checkpoint=None):

    print()

    print("=" * 70)
    print("InsightIQ Fine-Tuning")
    print("=" * 70)

    # ------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = load_tokenizer(

        config.BASE_MODEL,

    )

    # ------------------------------------------------------
    # Dataset
    # ------------------------------------------------------

    print("\nLoading instruction dataset...")

    dataset = load_instruction_dataset(

        str(config.INSTRUCTION_DATASET),

        tokenizer,

    )

    print(f"Training Samples : {len(dataset)}")

    # ------------------------------------------------------
    # Trainer
    # ------------------------------------------------------

    trainer = build_trainer(

        tokenizer=tokenizer,

        dataset=dataset,

    )

    # ------------------------------------------------------
    # Train
    # ------------------------------------------------------

    print()

    print("=" * 70)
    print("Starting Training")
    print("=" * 70)

    trainer.train(
       resume_from_checkpoint=resume_from_checkpoint,
)

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    print()

    print("=" * 70)
    print("Saving Adapter")
    print("=" * 70)

    trainer.save_model(

        str(config.OUTPUT_DIR),

    )

    tokenizer.save_pretrained(

        str(config.OUTPUT_DIR),

    )

    print()

    print("=" * 70)
    print("Training Completed")
    print("=" * 70)


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    train()