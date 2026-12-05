import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
OUTPUT_PATH = Path("data/processed/cleaned_customer_churn.csv")


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Handle missing values for zero-tenure customers
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df


if __name__ == "__main__":

    df = load_data()

    # Save cleaned dataset
    df.to_csv(OUTPUT_PATH, index=False)

    print("Data cleaning completed successfully!")
    print("Cleaned dataset shape:", df.shape)
    print("Saved cleaned dataset to:", OUTPUT_PATH)
    print("Missing values:", df.isnull().sum().sum())