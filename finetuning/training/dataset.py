"""
dataset.py

Loads and tokenizes the instruction dataset
for supervised fine-tuning.
"""

from __future__ import annotations

from datasets import load_dataset

from transformers import AutoTokenizer


import json
# ==========================================================
# LOAD TOKENIZER
# ==========================================================

def load_tokenizer(
    model_name: str,
):
    """
    Load tokenizer.
    """

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
    )

    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return tokenizer


# ==========================================================
# FORMAT EXAMPLE
# ==========================================================


def format_example(
    example,
    tokenizer,
):
    """
    Convert one instruction sample into
    Qwen chat format.
    """

    messages = [

        {
            "role": "system",
            "content": example["instruction"],
        },

        {
            "role": "user",
            "content": example["input"],
        },

        {
            "role": "assistant",
            "content": json.dumps(
                example["output"],
                ensure_ascii=False,
            ),
        },

    ]

    text = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=False,

    )

    return {

        "text": text,

    }
# ==========================================================
# LOAD DATASET
# ==========================================================

def load_instruction_dataset(
    dataset_path,
    tokenizer,
):

    dataset = load_dataset(
        "json",
        data_files=dataset_path,
        split="train",
    )

    dataset = dataset.map(

        lambda x: format_example(
            x,
            tokenizer,
        )

    )

    return dataset
# ==========================================================
# TOKENIZE
# ==========================================================

