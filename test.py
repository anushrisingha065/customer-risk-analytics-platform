import pandas as pd
from qwen import extract_customer_insight

df = pd.read_csv("saas_train_preprocessed.csv")

print(df.shape)

df.head()

sample_df = df.sample(
    n=50,
    random_state=42
).reset_index(drop=True)

results = []

failed = []

for i, row in sample_df.iterrows():

    print(f"{i+1}/{len(sample_df)}")

    try:

        result = extract_customer_insight(

            text=row["Last_Support_Ticket"],

            source="support"

        )

        results.append(result)

    except Exception as e:

        print("=" * 60)
        print(f"FAILED SAMPLE {i}")
        print(e)
        print("=" * 60)

        failed.append(i)

        results.append(None)


records = []

for idx, result in enumerate(results):

    if result is None:
        continue

    records.append({

        "Ticket":
            sample_df.iloc[idx]["Last_Support_Ticket"],

        "TrueChurn":
            sample_df.iloc[idx]["Churn"],

        "Sentiment":
            result.insight.sentiment.value,

        "Emotion":
            result.insight.emotion.value,

        "Intent":
            result.insight.intent.value,

        "Category":
            result.insight.complaint_category.value,

        "Urgency":
            result.insight.urgency.value,

        "BusinessImpact":
            result.insight.business_impact.value,

        "CustomerSatisfaction":
            result.insight.customer_satisfaction.value,

        "Summary":
            result.insight.executive_summary,

        "Recommendation":
            result.insight.recommended_action,

    })

evaluation = pd.DataFrame(records)




evaluation.head(10)



evaluation.to_csv(
    "qwen_evaluation.csv",
    index=False
)