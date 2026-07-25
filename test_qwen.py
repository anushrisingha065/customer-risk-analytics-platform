"""
test_qwen.py

Loads the base Qwen model and your LoRA adapter
(checkpoint-700) and generates one prediction.
"""

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel


# -------------------------------------------------------
# PATHS
# -------------------------------------------------------

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

ADAPTER = "finetuning/checkpoints/checkpoint-700"


# -------------------------------------------------------
# LOAD TOKENIZER
# -------------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# -------------------------------------------------------
# LOAD BASE MODEL
# -------------------------------------------------------

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(

    BASE_MODEL,

    torch_dtype=torch.float16,

    device_map="auto",

    trust_remote_code=True,

)


# -------------------------------------------------------
# LOAD LORA
# -------------------------------------------------------

print("Loading LoRA checkpoint...")

model = PeftModel.from_pretrained(

    base_model,

    ADAPTER,

)

model.eval()

print("✓ Model Ready")


# -------------------------------------------------------
# PROMPT
# -------------------------------------------------------

instruction = """You are InsightIQ, an expert Business Intelligence Analyst specializing in SaaS products and digital platforms.

Analyze the customer text and generate:

1. Executive Summary
2. Recommended Action
3. Structured Business Feature Vector

Return ONLY valid JSON.
"""

customer_text = """
The app crashes every time I upload a CSV.
I'm extremely frustrated and considering cancelling.
"""

messages = [

    {
        "role": "system",
        "content": instruction,
    },

    {
        "role": "user",
        "content": customer_text,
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

).to(model.device)


# -------------------------------------------------------
# GENERATE
# -------------------------------------------------------

with torch.no_grad():

    output = model.generate(

        **inputs,

        max_new_tokens=512,

        temperature=0.0,

        do_sample=False,

    )


response = tokenizer.decode(

    output[0],

    skip_special_tokens=True,

)

print()

print("=" * 80)

print(response)

print("=" * 80)