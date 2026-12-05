import pandas as pd
import joblib

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from preprocessing import preprocessor


# Dataset paths
TRAIN_PATH = Path("data/processed/splits/train.csv")
VAL_PATH = Path("data/processed/splits/validation.csv")

ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

X_train = train_df.drop(columns=["Churn"])
y_train = train_df["Churn"].map({"No": 0, "Yes": 1})

X_val = val_df.drop(columns=["Churn"])
y_val = val_df["Churn"].map({"No": 0, "Yes": 1})


# Define models
models = {
    "Dummy Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# Train and evaluate models
results = []
trained_models = {}

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1 Score": f1_score(y_val, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "PR-AUC": average_precision_score(y_val, probabilities)
    }

    results.append(metrics)
    trained_models[model_name] = pipeline

    print(f"\n{model_name} training completed!")


# Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.round(4).to_string(index=False))


# Select best model based on validation PR-AUC
best_model_name = results_df.sort_values(
    by="PR-AUC",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

# Save selected model
joblib.dump(
    best_model,
    ARTIFACT_DIR / "churn_pipeline.joblib"
)

print("\nBest Model:", best_model_name)
print("Model saved successfully!")