import pandas as pd

from models.trainer import Trainer


def main():

    print("=" * 60)
    print("Loading Training Dataset")
    print("=" * 60)

    df = pd.read_csv(
        "models/business_risk_training.csv"
    )

    trainer = Trainer(

        dataframe=df,

        target_column="risk_score",

        continuous_features=[

            "sentiment",
            "emotion",
            "urgency",
            "business_impact",
            "customer_satisfaction",

        ],

        categorical_features=[

            "intent",
            "complaint_category",

        ],

    )

    trainer.train()

    trainer.save_model(

        "models/business_risk_gam.pkl"

    )

    print()
    print("=" * 60)
    print("Training Finished!")
    print("=" * 60)


if __name__ == "__main__":
    main()