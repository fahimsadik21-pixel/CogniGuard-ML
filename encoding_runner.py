"""
==========================================================
CogniGuard-ML

Encoding Runner

Purpose:
Generate encoded dataset for linear models.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd

from src.training.encoder import DatasetEncoder


def main():

    print("=" * 60)
    print("ENCODING RUNNER")
    print("=" * 60)

    # ======================================================
    # Load Final Dataset
    # ======================================================

    print("\nLoading Final ML Dataset...")

    df = pd.read_csv(
        "results/ml_dataset_final.csv"
    )

    print(f"Original Shape : {df.shape}")

    # ======================================================
    # Encoding
    # ======================================================

    encoder = DatasetEncoder(df)

    encoded_df = encoder.encode()

    # ======================================================
    # Save
    # ======================================================

    encoded_df.to_csv(
        "results/encoded_dataset.csv",
        index=False
    )

    print("\nEncoded Dataset Saved Successfully.")

    print("Location : results/encoded_dataset.csv")

    print(f"Final Shape : {encoded_df.shape}")


if __name__ == "__main__":
    main()