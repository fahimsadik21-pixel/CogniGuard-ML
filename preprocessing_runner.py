"""
==========================================================
CogniGuard-ML

Preprocessing Runner

Purpose:
Create ML-ready dataset using clinically selected features.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd

from src.features.selected_features import (
    TARGET,
    SELECTED_FEATURES
)


def main():

    print("=" * 60)
    print("PREPROCESSING RUNNER")
    print("=" * 60)

    # ======================================================
    # Load Clean Dataset
    # ======================================================

    print("\nLoading Clean Dataset...")

    df = pd.read_csv(
        "results/clean_dataset.csv"
    )

    print("Dataset Shape :", df.shape)

    # ======================================================
    # Feature Verification
    # ======================================================

    print("\n" + "=" * 60)
    print("FEATURE VERIFICATION")
    print("=" * 60)

    available_features = [
        feature
        for feature in SELECTED_FEATURES
        if feature in df.columns
    ]

    missing_features = [
        feature
        for feature in SELECTED_FEATURES
        if feature not in df.columns
    ]

    print(f"Requested Features : {len(SELECTED_FEATURES)}")
    print(f"Available Features : {len(available_features)}")
    print(f"Missing Features   : {len(missing_features)}")

    if missing_features:

        print("\nMissing Feature List")

        for feature in missing_features:
            print(" -", feature)

    # ======================================================
    # Create ML Dataset
    # ======================================================

    final_columns = available_features + [TARGET]

    ml_df = df[final_columns].copy()

    print("\nML Dataset Shape :", ml_df.shape)

    # ======================================================
    # Save
    # ======================================================

    ml_df.to_csv(
        "results/ml_dataset.csv",
        index=False
    )

    print("\nML Dataset Saved Successfully.")
    print("\nLocation : results/ml_dataset.csv")


if __name__ == "__main__":
    main()