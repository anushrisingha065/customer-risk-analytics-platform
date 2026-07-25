import pandas as pd

from feature_engineering.cleaner import clean_dataset
from feature_engineering.validator import validate_dataset

df = pd.read_csv("datasets/saas_train_preprocessed.csv")

df = clean_dataset(df)

validate_dataset(df)