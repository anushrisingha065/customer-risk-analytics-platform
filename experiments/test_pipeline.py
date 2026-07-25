import pandas as pd

from feature_engineering import build_feature_dataset

df = pd.read_csv("datasets/saas_train_preprocessed.csv")

sample = df.head(5)

feature_df = build_feature_dataset(sample)

print(feature_df.head())

print(feature_df.columns)