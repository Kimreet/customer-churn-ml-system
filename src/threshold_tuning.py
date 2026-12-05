import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# Load validation data
VAL_PATH = Path("data/processed/splits/validation.csv")

val_df = pd.read_csv(VAL_PATH)

X_val = val_df.drop(columns=["Churn"])
y_val = val_df["Churn"].map({"No": 0, "Yes": 1})

# Load trained model
model = joblib.load("artifacts/churn_pipeline.joblib")

# Generate churn probabilities
probabilities = model.predict_proba(X_val)[:, 1]

# Evaluate different thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON:")
print(results_df.round(4).to_string(index=False))

# Display validation PR-AUC
print(
    "\nValidation PR-AUC:",
    round(average_precision_score(y_val, probabilities), 4)
)