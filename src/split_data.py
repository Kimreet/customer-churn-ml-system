import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Define project paths
DATA_PATH = Path("data/processed/cleaned_customer_churn.csv")
OUTPUT_DIR = Path("data/processed/splits")

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save datasets
X_train.assign(Churn=y_train).to_csv(
    OUTPUT_DIR / "train.csv", index=False
)

X_val.assign(Churn=y_val).to_csv(
    OUTPUT_DIR / "validation.csv", index=False
)

X_test.assign(Churn=y_test).to_csv(
    OUTPUT_DIR / "test.csv", index=False
)

# Display results
print("Data splitting completed successfully!")

print("\nTraining dataset:", X_train.shape)
print("Validation dataset:", X_val.shape)
print("Testing dataset:", X_test.shape)

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nValidation churn distribution:")
print(y_val.value_counts(normalize=True) * 100)

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True) * 100)