"""
==========================================================
CogniGuard-ML

Missing Value Analysis Runner

==========================================================
"""

import pandas as pd


def main():

    print("=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(
        "results/ml_dataset.csv"
    )

    print("\nDataset Shape :", df.shape)

    missing = pd.DataFrame({

        "Feature": df.columns,

        "Missing_Count": df.isna().sum(),

        "Missing_Percentage":

            round(
                df.isna().mean()*100,
                2
            )

    })

    missing = missing.sort_values(

        "Missing_Percentage",

        ascending=False

    )

    print()

    print(missing)

    missing.to_csv(

        "results/reports/missing_value_report.csv",

        index=False

    )

    print("\nReport Saved Successfully.")


if __name__ == "__main__":
    main()