
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# File paths
TEST_PATH = Path("data/processed/splits/test.csv")
MODEL_PATH = Path("artifacts/churn_pipeline.joblib")

# Load test dataset
test_df = pd.read_csv(TEST_PATH)

X_test = test_df.drop(columns=["Churn"])
y_test = test_df["Churn"].map({"No": 0, "Yes": 1})

# Load selected trained model
model = joblib.load(MODEL_PATH)

# Load the selected threshold
threshold = 0.55

# Generate predictions
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# Calculate evaluation metrics
print("\nFINAL TEST SET EVALUATION")
print("=" * 50)
print("Selected Threshold:", threshold)

print("\nEvaluation Metrics:")
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)
