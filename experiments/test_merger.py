import pandas as pd

from feature_engineering.cleaner import clean_dataset
from feature_engineering.merger import merge_row

from qwen import extract_customer_insight


df = pd.read_csv("datasets/saas_train_preprocessed.csv")

df = clean_dataset(df)

row = df.iloc[0]

print("=" * 70)
print("Original Dataset Row")
print("=" * 70)

print(row)

print()

print("=" * 70)
print("Running Qwen...")
print("=" * 70)

result = extract_customer_insight(
    text=row["Last_Support_Ticket"],
    source="support",
)

print()

print("=" * 70)
print("Merged Row")
print("=" * 70)

merged = merge_row(
    row,
    result,
)

for key, value in merged.items():
    print(f"{key}: {value}")