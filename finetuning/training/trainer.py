"""
trainer.py

Builds the LoRA fine-tuning trainer for InsightIQ.
"""

from __future__ import annotations

import torch

from transformers import (

    AutoModelForCausalLM,
    BitsAndBytesConfig,

)

from peft import (

    get_peft_model,

)

from trl import (

    SFTTrainer,
    SFTConfig,

)

from finetuning import config

from finetuning.training.lora import (
    build_lora_config,
)


# ==========================================================
# QUANTIZATION
# ==========================================================

def build_bnb_config():

    return BitsAndBytesConfig(

        load_in_4bit=True,

        bnb_4bit_quant_type="nf4",

        bnb_4bit_compute_dtype=torch.float16,

        bnb_4bit_use_double_quant=True,

    )


# ==========================================================
# LOAD MODEL
# ==========================================================

def load_model():

    print()

    print("=" * 70)
    print("Loading Base Model")
    print("=" * 70)

    model = AutoModelForCausalLM.from_pretrained(

        config.BASE_MODEL,

        quantization_config=build_bnb_config(),

        device_map={"": 0},

        torch_dtype=torch.float16,

        trust_remote_code=True,

    )

    model.config.use_cache = False

    model.gradient_checkpointing_enable()

    print("✓ Model loaded")

    return model


# ==========================================================
# APPLY LORA
# ==========================================================

def apply_lora(

    model,

):

    print()

    print("=" * 70)
    print("Applying LoRA")
    print("=" * 70)

    lora_config = build_lora_config()

    model = get_peft_model(

        model,

        lora_config,

    )

    model.print_trainable_parameters()

    return model

# ==========================================================
# TRAINING CONFIG
# ==========================================================

def build_training_arguments():

    return SFTConfig(

        output_dir=str(config.OUTPUT_DIR),

        learning_rate=config.LEARNING_RATE,

        num_train_epochs=config.NUM_EPOCHS,

        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,

        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,

        weight_decay=config.WEIGHT_DECAY,

        warmup_ratio=config.WARMUP_RATIO,

        logging_steps=config.LOGGING_STEPS,

        save_steps=config.SAVE_STEPS,

        save_total_limit=config.SAVE_TOTAL_LIMIT,

        report_to=config.REPORT_TO,

        seed=config.SEED,

        # Precision
        fp16=False,
        bf16=False,
        max_grad_norm=1.0,

        # Training
        gradient_checkpointing=True,

        optim="paged_adamw_32bit",

        # Dataset
        dataset_text_field="text",

        max_length=config.MAX_SEQ_LENGTH,

        packing=False,

    )

# ==========================================================
# BUILD TRAINER
# ==========================================================

def build_trainer(

    tokenizer,

    dataset,

):

    print()

    print("=" * 70)
    print("Building Trainer")
    print("=" * 70)

    model = load_model()

    model = apply_lora(model)

    trainer = SFTTrainer(

        model=model,

        args=build_training_arguments(),

        train_dataset=dataset,

        processing_class=tokenizer,

    )

    print("✓ Trainer Ready")

    return trainer