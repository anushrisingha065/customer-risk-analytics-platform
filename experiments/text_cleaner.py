import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


import pandas as pd

from feature_engineering.cleaner import clean_dataset

df = pd.read_csv("saas_train_preprocessed.csv")

clean_df = clean_dataset(df)

print(clean_df.head())

print(clean_df.shape)

print(clean_df.isnull().sum())