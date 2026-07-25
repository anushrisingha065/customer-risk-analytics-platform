from models.pipeline import InsightIQPipeline

pipeline = InsightIQPipeline(
    pygam_model_path="models/business_risk_gam.pkl"
)

result = pipeline.analyze(
"""
The application crashes every time I upload invoices.

I have contacted support three times.

I am extremely disappointed and will cancel my subscription if this isn't fixed.
"""
)

print()

print("=" * 80)

print(result)

print("=" * 80)