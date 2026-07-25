"""
inference.py

Run inference using the fine-tuned InsightIQ LoRA adapter.
"""

from __future__ import annotations

import torch

from transformers import (

    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,

)

from peft import (

    PeftModel,

)

from finetuning import config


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

def load_model(
    adapter_path: str,
):
    """
    Load the base Qwen model together with
    the fine-tuned LoRA adapter.
    """

    print()

    print("=" * 70)
    print("Loading LoRA Model")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(

        adapter_path,

    )

    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(

        config.BASE_MODEL,

        quantization_config=build_bnb_config(),

        device_map="auto",

        torch_dtype=torch.float16,

        trust_remote_code=True,

    )

    model = PeftModel.from_pretrained(

        base_model,

        adapter_path,

    )

    model.eval()

    print("✓ Model loaded")

    return tokenizer, model


# ==========================================================
# GENERATE
# ==========================================================

def generate(

    tokenizer,

    model,

    system_prompt: str,

    user_prompt: str,

):

    messages = [

        {

            "role": "system",

            "content": system_prompt,

        },

        {

            "role": "user",

            "content": user_prompt,

        },

    ]

    prompt = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True,

    )

    inputs = tokenizer(

        prompt,

        return_tensors="pt",

    )

    device = next(model.parameters()).device

    inputs = {

        key: value.to(device)

        for key, value in inputs.items()

    }

    with torch.no_grad():

        outputs = model.generate(

            input_ids=inputs["input_ids"],

            attention_mask=inputs["attention_mask"],

            max_new_tokens=config.MAX_NEW_TOKENS,

            do_sample=False,

            temperature=None,

            top_p=None,

            pad_token_id=tokenizer.pad_token_id,

            eos_token_id=tokenizer.eos_token_id,

        )

    generated = outputs[0][

        inputs["input_ids"].shape[-1]:

    ]

    response = tokenizer.decode(

        generated,

        skip_special_tokens=True,

    ).strip()

    return response


# ==========================================================
# QUICK INFERENCE
# ==========================================================

def predict(

    adapter_path: str,

    system_prompt: str,

    user_prompt: str,

):

    tokenizer, model = load_model(

        adapter_path,

    )

    return generate(

        tokenizer,

        model,

        system_prompt,

        user_prompt,

    )