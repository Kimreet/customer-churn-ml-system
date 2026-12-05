
import pandas as pd
import numpy as np
from pathlib import Path

# Reference dataset: original training data
REFERENCE_PATH = Path("data/processed/splits/train.csv")

# Current dataset: validation data used as a simulated incoming dataset
CURRENT_PATH = Path("data/processed/splits/validation.csv")

# Features selected for drift monitoring
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index (PSI)
    between reference and current data.
    """

    # Create bins using reference data
    breakpoints = np.unique(
        np.percentile(
            reference,
            np.linspace(0, 100, bins + 1)
        )
    )

    # Avoid invalid calculations if there are too few unique values
    if len(breakpoints) < 2:
        return 0.0

    # Assign observations to bins
    reference_counts, _ = np.histogram(
        reference,
        bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current,
        bins=breakpoints
    )

    # Add a small value to avoid division by zero
    epsilon = 0.0001

    reference_percentages = (
        reference_counts / len(reference)
    ) + epsilon

    current_percentages = (
        current_counts / len(current)
    ) + epsilon

    # Calculate PSI
    psi_values = (
        current_percentages - reference_percentages
    ) * np.log(
        current_percentages / reference_percentages
    )

    return np.sum(psi_values)


if __name__ == "__main__":

    reference_df = pd.read_csv(REFERENCE_PATH)
    current_df = pd.read_csv(CURRENT_PATH)

    print("\nDATA DRIFT MONITORING REPORT")
    print("=" * 50)

    for feature in FEATURES:

        psi_score = calculate_psi(
            reference_df[feature].dropna().values,
            current_df[feature].dropna().values
        )

        if psi_score < 0.10:
            status = "No significant drift"
        elif psi_score < 0.20:
            status = "Moderate drift"
        else:
            status = "Significant drift"

        print(f"\nFeature: {feature}")
        print(f"PSI Score: {psi_score:.4f}")
        print(f"Drift Status: {status}")

    print("\nDrift monitoring completed successfully!")
