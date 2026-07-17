"""
==========================================================
CogniGuard-ML

Split Runner

Purpose:
Generate reproducible train-test datasets.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd

from src.training.splitter import DatasetSplitter


TARGET = "CIMEMLO1"


def main():

    print("=" * 60)
    print("TRAIN TEST SPLIT")
    print("=" * 60)

    df = pd.read_csv(
        "results/encoded_dataset.csv"
    )

    splitter = DatasetSplitter(
        df,
        TARGET
    )

    X_train, X_test, y_train, y_test = splitter.split()

    # ==========================================
    # Save
    # ==========================================

    X_train.to_csv(
        "results/X_train.csv",
        index=False
    )

    X_test.to_csv(
        "results/X_test.csv",
        index=False
    )

    y_train.to_csv(
        "results/y_train.csv",
        index=False
    )

    y_test.to_csv(
        "results/y_test.csv",
        index=False
    )

    print("\nTrain/Test datasets saved successfully.")


if __name__ == "__main__":
    main()