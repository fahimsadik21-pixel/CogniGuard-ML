"""
==========================================================
CogniGuard-ML

Imputation Runner

==========================================================
"""

import pandas as pd


def main():

    print("=" * 60)
    print("IMPUTATION RUNNER")
    print("=" * 60)

    df = pd.read_csv(
        "results/ml_dataset.csv"
    )

    print("\nOriginal Shape :", df.shape)

    # ==========================================
    # Median Imputation
    # ==========================================

    df["_BMI5"] = df["_BMI5"].fillna(
        df["_BMI5"].median()
    )

    # ==========================================
    # Mode Imputation
    # ==========================================

    categorical_columns = [

        "_RACE",
        "EDUCA",
        "INCOME3",
        "ALCDAY4",
        "GENHLTH",
        "PHYSHLTH",
        "MENTHLTH",
        "CHCKDNY2",
        "CVDSTRK3",
        "CHCCOPD3"

    ]

    for col in categorical_columns:

        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

    print("\nRemaining Missing Values")

    print(df.isna().sum())

    df.to_csv(

        "results/ml_dataset_imputed.csv",

        index=False

    )

    print("\nImputed Dataset Saved Successfully.")


if __name__ == "__main__":
    main()