"""
config.py

Configuration for the InsightIQ fine-tuning pipeline.
"""

from pathlib import Path

# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# ==========================================================
# DATASET DIRECTORIES
# ==========================================================

RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"

MERGED_DATA_DIR = PROJECT_ROOT / "datasets" / "merged"

ANNOTATED_DATA_DIR = PROJECT_ROOT / "datasets" / "annotated"

INSTRUCTION_DATA_DIR = PROJECT_ROOT / "datasets" / "instruction"

# ==========================================================
# PROMPTS
# ==========================================================

PROMPT_DIR = PROJECT_ROOT / "prompts"

SYSTEM_PROMPT = PROMPT_DIR / "system_prompt.txt"

ANNOTATION_PROMPT = PROMPT_DIR / "annotation_prompt.txt"

# ==========================================================
# OUTPUT FILES
# ==========================================================

MERGED_DATASET = MERGED_DATA_DIR / "merged_business_text.csv"

ANNOTATED_DATASET = ANNOTATED_DATA_DIR / "annotated_business_text.csv"

INSTRUCTION_DATASET = (
    INSTRUCTION_DATA_DIR /
    "insightiq_instruction_dataset.jsonl"
)

# ==========================================================
# MODEL
# ==========================================================

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

MAX_NEW_TOKENS = 512

TEMPERATURE = 0.0

TOP_P = 0.9

# ==========================================================
# TRAINING
# ==========================================================

OUTPUT_DIR = PROJECT_ROOT / "checkpoints"

LOGGING_DIR = PROJECT_ROOT / "logs"

NUM_EPOCHS = 3

# Lower learning rate for stable QLoRA training
LEARNING_RATE = 2e-5

TRAIN_BATCH_SIZE = 2

EVAL_BATCH_SIZE = 2

GRADIENT_ACCUMULATION = 8

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

LOGGING_STEPS = 10

SAVE_STEPS = 100

SAVE_TOTAL_LIMIT = 2

MAX_SEQ_LENGTH = 1024

REPORT_TO = "none"

SEED = 42

# ==========================================================
# LORA
# ==========================================================

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

LORA_BIAS = "none"

TARGET_MODULES = [

    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",

    "gate_proj",
    "up_proj",
    "down_proj",

]