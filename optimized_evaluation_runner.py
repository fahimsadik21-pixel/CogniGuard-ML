"""
==========================================================
CogniGuard-ML

Optimized Model Evaluation Runner

Purpose:
Evaluate the optimized LightGBM model on the untouched
held-out test set and compare it with the baseline
LightGBM model.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import pandas as pd

from src.training.metrics import MetricsEvaluator


def main():

    print("=" * 60)
    print("OPTIMIZED LIGHTGBM FINAL EVALUATION")
    print("=" * 60)

    # ======================================================
    # Output Directory
    # ======================================================

    os.makedirs(
        "results/reports",
        exist_ok=True
    )

    # ======================================================
    # Load Held-Out Test Data
    # ======================================================

    print("\nLoading Held-Out Test Dataset...")

    X_test = pd.read_csv(
        "results/X_test.csv"
    )

    y_test = pd.read_csv(
        "results/y_test.csv"
    ).squeeze("columns")

    print(
        "Test Feature Shape :",
        X_test.shape
    )

    print(
        "Test Target Shape  :",
        y_test.shape
    )

    # ======================================================
    # Load Optimized Model
    # ======================================================

    print("\nLoading Optimized LightGBM Model...")

    model = joblib.load(
        "results/models/optimized_lightgbm.pkl"
    )

    # ======================================================
    # Prediction
    # ======================================================

    print("\nEvaluating Optimized LightGBM...")

    prediction = model.predict(
        X_test
    )

    probability = model.predict_proba(
        X_test
    )[:, 1]

    # ======================================================
    # Metrics
    # ======================================================

    results, matrix = MetricsEvaluator.evaluate(
        y_test,
        prediction,
        probability
    )

    # ======================================================
    # Display Results
    # ======================================================

    print("\nMODEL PERFORMANCE")

    print("=" * 60)

    for metric, value in results.items():

        print(
            f"{metric:<22}: {value:.4f}"
        )

    print("\nCONFUSION MATRIX")

    print("=" * 60)

    print(matrix)

    # ======================================================
    # Save Optimized Evaluation
    # ======================================================

    optimized_result = {

        "Model": "Optimized LightGBM",

        **results

    }

    optimized_result_df = pd.DataFrame(
        [optimized_result]
    )

    optimized_result_df.to_csv(

        "results/reports/optimized_lightgbm_results.csv",

        index=False

    )

    # ======================================================
    # Baseline Comparison
    # ======================================================

    baseline_results = pd.read_csv(
        "results/reports/baseline_results.csv"
    )

    baseline_lightgbm = baseline_results[

        baseline_results["Model"] == "LightGBM"

    ].copy()

    if baseline_lightgbm.empty:

        print(
            "\nWARNING: Baseline LightGBM result not found."
        )

    else:

        baseline_lightgbm["Model"] = (
            "Baseline LightGBM"
        )

        comparison = pd.concat(

            [
                baseline_lightgbm,
                optimized_result_df
            ],

            ignore_index=True

        )

        comparison.to_csv(

            "results/reports/"
            "baseline_vs_optimized_lightgbm.csv",

            index=False

        )

        print("\nBASELINE VS OPTIMIZED")

        print("=" * 60)

        display_columns = [

            "Model",

            "Accuracy",

            "Balanced_Accuracy",

            "Precision",

            "Recall",

            "F1",

            "ROC_AUC",

            "MCC",

            "Brier_Score"

        ]

        print(

            comparison[
                display_columns
            ].to_string(index=False)

        )

        # ==================================================
        # Metric Difference
        # ==================================================

        print("\nMETRIC DIFFERENCE")

        print("=" * 60)

        baseline_row = comparison.iloc[0]

        optimized_row = comparison.iloc[1]

        metric_columns = [

            "Accuracy",

            "Balanced_Accuracy",

            "Precision",

            "Recall",

            "F1",

            "ROC_AUC",

            "MCC",

            "Cohen_Kappa",

            "Brier_Score"

        ]

        differences = {}

        for metric in metric_columns:

            difference = (

                optimized_row[metric]

                - baseline_row[metric]

            )

            differences[metric] = difference

            print(

                f"{metric:<22}: {difference:+.4f}"

            )

        difference_df = pd.DataFrame(

            [
                {
                    "Comparison":
                    "Optimized minus Baseline",

                    **differences
                }
            ]

        )

        difference_df.to_csv(

            "results/reports/"
            "lightgbm_optimization_improvement.csv",

            index=False

        )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print("FINAL EVALUATION COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("\nSaved Files")

    print(
        "1. results/reports/"
        "optimized_lightgbm_results.csv"
    )

    print(
        "2. results/reports/"
        "baseline_vs_optimized_lightgbm.csv"
    )

    print(
        "3. results/reports/"
        "lightgbm_optimization_improvement.csv"
    )


if __name__ == "__main__":

    main()