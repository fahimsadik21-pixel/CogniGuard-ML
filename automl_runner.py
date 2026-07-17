"""
==========================================================
CogniGuard-ML

Cross-Validated AutoML Runner

Purpose:
Automatically select the best candidate model using
development-only cross-validation results.

The held-out test set is not accessed.

Author:
SK Fahim Sadik
==========================================================
"""

import os

from src.automl.model_selector import AutoMLSelector


def main():

    print("=" * 60)

    print("CROSS-VALIDATED AUTOML MODEL SELECTION")

    print("=" * 60)

    # ======================================================
    # Output Directory
    # ======================================================

    os.makedirs(

        "results/reports",

        exist_ok=True

    )

    # ======================================================
    # Initialize AutoML Selector
    # ======================================================

    selector = AutoMLSelector(

        "results/reports/"
        "cv_baseline_results.csv"

    )

    # ======================================================
    # Generate Ranking
    # ======================================================

    print(

        "\nLoading development-only "
        "cross-validation results..."

    )

    ranking = selector.select()

    # ======================================================
    # Display Selection Policy
    # ======================================================

    print("\nSelection Policy")

    print("=" * 60)

    print(

        "Primary Criterion     : F1"

    )

    print(

        "First Tie-Breaker     : MCC"

    )

    print(

        "Second Tie-Breaker    : ROC-AUC"

    )

    print(

        "Third Tie-Breaker     : Recall"

    )

    print(

        "\nHeld-out test metrics are NOT "
        "used for model selection."

    )

    # ======================================================
    # Display Ranking
    # ======================================================

    print("\nMODEL RANKING")

    print("=" * 60)

    display_columns = [

        "Rank",

        "Model",

        "F1",

        "MCC",

        "ROC_AUC",

        "Recall",

        "Balanced_Accuracy",

        "Brier_Score"

    ]

    print(

        ranking[

            display_columns

        ].to_string(

            index=False

        )

    )

    # ======================================================
    # Best Model
    # ======================================================

    best_model = ranking.iloc[[0]].copy()

    print("\nSELECTED MODEL")

    print("=" * 60)

    print(

        best_model[

            display_columns

        ].to_string(

            index=False

        )

    )

    # ======================================================
    # Save AutoML Results
    # ======================================================

    ranking.to_csv(

        "results/reports/"
        "automl_cv_model_ranking.csv",

        index=False

    )

    best_model.to_csv(

        "results/reports/"
        "selected_model.csv",

        index=False

    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(

        "AUTOML MODEL SELECTION "
        "COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/"
        "automl_cv_model_ranking.csv"

    )

    print(

        "2. results/reports/"
        "selected_model.csv"

    )


if __name__ == "__main__":

    main()