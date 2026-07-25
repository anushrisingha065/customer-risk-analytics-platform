"""
tests the trainer construction.
"""

from finetuning.training.dataset import (
    load_instruction_dataset,
    load_tokenizer,
)

from finetuning.training.trainer import (
    build_trainer,
)

from finetuning import config


# ==========================================================
# LOAD TOKENIZER
# ==========================================================

tokenizer = load_tokenizer(
    config.BASE_MODEL,
)

print("✓ Tokenizer loaded")


# ==========================================================
# LOAD DATASET
# ==========================================================

dataset = load_instruction_dataset(
    str(config.INSTRUCTION_DATASET),
    tokenizer,
)

print(f"✓ Dataset loaded ({len(dataset)} samples)")


# ==========================================================
# BUILD TRAINER
# ==========================================================

trainer = build_trainer(
    tokenizer=tokenizer,
    dataset=dataset,
)

print()
print("=" * 70)
print("Trainer Successfully Built")
print("=" * 70)
print(trainer)