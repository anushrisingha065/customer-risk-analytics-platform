from finetuning.training.dataset import (
    load_instruction_dataset,
    load_tokenizer,
    tokenize_dataset,
)

dataset = load_instruction_dataset(
    "finetuning/datasets/instruction/insightiq_instruction_dataset.jsonl"
)

print(dataset[0])

tokenizer = load_tokenizer(
    "Qwen/Qwen2.5-0.5B-Instruct"
)

dataset = tokenize_dataset(
    dataset,
    tokenizer,
)

print(dataset[0].keys())
print(len(dataset))