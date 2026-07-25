from finetuning.training.inference import (

    load_model,

    generate,

)

SYSTEM = """
You are InsightIQ.
"""

USER = """
The dashboard is extremely slow and our whole sales team is blocked.
"""

tokenizer, model = load_model(

    "finetuning/checkpoints",

)

response = generate(

    tokenizer,

    model,

    SYSTEM,

    USER,

)

print(response)