"""
==========================================================
CogniGuard-ML

Comparison Runner

Purpose:
Generate baseline comparison report.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd

from src.training.comparison import ModelComparison


def main():

    print("=" * 60)
    print("BASELINE MODEL COMPARISON")
    print("=" * 60)

    comparison = ModelComparison(

        "results/reports/baseline_results.csv"

    )

    ranking = comparison.compare()

    print("\nMODEL RANKING")

    print("=" * 60)

    print(ranking)

    ranking.to_csv(

        "results/reports/comparison_table.csv",

        index=False

    )

    best = comparison.best_model()

    pd.DataFrame(

        [best]

    ).to_csv(

        "results/reports/best_baseline_model.csv",

        index=False

    )

    print("\nBest Baseline Model")

    print("=" * 60)

    print(best)

    print("\nComparison Report Saved Successfully.")

    print(

        "\nLocation : results/reports/"

    )


if __name__ == "__main__":

    main()