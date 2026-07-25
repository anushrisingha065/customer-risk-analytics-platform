import pandas as pd
import joblib

model = joblib.load(
    "models/business_risk_gam.pkl"
)

sample = pd.DataFrame([{

    "sentiment": 2,
    "emotion": 6,
    "urgency": 3,
    "business_impact": 2,
    "customer_satisfaction": 2,
    "intent": 8,
    "complaint_category": 7,

}])

prediction = model.predict(sample)[0]

print(prediction)