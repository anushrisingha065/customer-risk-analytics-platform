from finetuning.annotation.merger import (
    merge_datasets,
    save_dataset,
)

datasets = [

    {
        "path":"finetuning/datasets/raw/saas_train_preprocessed.csv",

        "text":"Last_Support_Ticket",

        "source":"saas",
    },

    {
        "path":"finetuning/datasets/raw/amazon_reviews_preprocessed.csv",

        "text":"Review Text",

        "title":"Review Title",

        "label":"Rating",

        "source":"amazon",
    },

]

df = merge_datasets(datasets)

save_dataset(
    df,
    "finetuning/datasets/merged/merged_business_text.csv",
)