"""
==========================================================
CogniGuard-ML

Quality Check Runner

Purpose:
Validate the final ML dataset before model training.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


def main():

    print("=" * 60)
    print("DATA QUALITY VALIDATION")
    print("=" * 60)

    # ======================================================
    # Load Dataset
    # ======================================================

    df = pd.read_csv(
        "results/ml_dataset_imputed.csv"
    )

    print(f"\nOriginal Dataset Shape : {df.shape}")

    # ======================================================
    # Duplicate Check & Removal
    # ======================================================

    duplicate_rows = df.duplicated().sum()

    print(f"\nDuplicate Rows Found : {duplicate_rows}")

    before = len(df)

    df = df.drop_duplicates().reset_index(drop=True)

    after = len(df)

    print(f"Duplicate Rows Removed : {before - after}")

    print(f"Dataset Shape After Removal : {df.shape}")

    # ======================================================
    # Missing Value Check
    # ======================================================

    total_missing = df.isna().sum().sum()

    print(f"\nTotal Missing Values : {total_missing}")

    # ======================================================
    # Constant Column Check
    # ======================================================

    constant_columns = []

    for col in df.columns:

        if df[col].nunique(dropna=False) == 1:

            constant_columns.append(col)

    print(f"Constant Columns : {len(constant_columns)}")

    if constant_columns:

        print("\nConstant Feature List")

        for col in constant_columns:

            print(f"- {col}")

    # ======================================================
    # Data Types
    # ======================================================

    print("\nData Types")

    print(df.dtypes)

    # ======================================================
    # Target Distribution
    # ======================================================

    print("\nTarget Distribution")

    print(df["CIMEMLO1"].value_counts())

    # ======================================================
    # Save Final Dataset
    # ======================================================

    df.to_csv(
        "results/ml_dataset_final.csv",
        index=False
    )

    print("\nFinal ML Dataset Saved Successfully.")

    print("Location : results/ml_dataset_final.csv")

    print("\nQuality Validation Completed Successfully.")


if __name__ == "__main__":
    main()