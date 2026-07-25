from models.metrics import *

y_true = [0,1,1,0,1]

y_pred = [0,1,0,0,1]

y_prob = [0.1,0.8,0.4,0.2,0.9]

metrics = classification_metrics(
    y_true,
    y_pred,
    y_prob,
)

print_metrics(metrics)

print()

print(get_confusion_matrix(
    y_true,
    y_pred,
))

print()

print(get_classification_report(
    y_true,
    y_pred,
))