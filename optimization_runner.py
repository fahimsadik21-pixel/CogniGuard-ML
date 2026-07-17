"""
==========================================================
CogniGuard-ML

Optimization Runner

Purpose:
Perform leakage-resistant LightGBM hyperparameter
optimization using Optuna and Stratified Cross-Validation.

The held-out test set remains untouched during tuning.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import pandas as pd

from src.optimization.lightgbm_optimizer import LightGBMOptimizer


def main():

    print("=" * 60)
    print("LIGHTGBM HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    # ======================================================
    # Output Directories
    # ======================================================

    os.makedirs(
        "results/reports",
        exist_ok=True
    )

    os.makedirs(
        "results/models",
        exist_ok=True
    )

    # ======================================================
    # Load Training Data Only
    # ======================================================

    print("\nLoading Training Dataset...")

    X_train = pd.read_csv(
        "results/X_train.csv"
    )

    y_train = pd.read_csv(
        "results/y_train.csv"
    ).squeeze("columns")

    print(
        "Training Feature Shape :",
        X_train.shape
    )

    print(
        "Training Target Shape  :",
        y_train.shape
    )

    print(
        "\nHeld-out test data will NOT be used during optimization."
    )

    # ======================================================
    # Initialize Optimizer
    # ======================================================

    optimizer = LightGBMOptimizer(

        X_train=X_train,

        y_train=y_train,

        n_splits=5,

        random_state=42

    )

    # ======================================================
    # Run Optuna
    # ======================================================

    print("\nStarting Optuna Optimization...")

    print(
        "Cross-Validation : 5-Fold Stratified CV"
    )

    print(
        "Optimization Metric : ROC-AUC"
    )

    print(
        "Number of Trials : 30"
    )

    study = optimizer.optimize(

        n_trials=30

    )

    # ======================================================
    # Best Optimization Results
    # ======================================================

    best_parameters = optimizer.get_best_parameters()

    best_score = optimizer.get_best_score()

    best_score_std = optimizer.get_best_score_std()

    print("\n" + "=" * 60)

    print("BEST OPTIMIZATION RESULT")

    print("=" * 60)

    print("\nBest Parameters")

    for parameter, value in best_parameters.items():

        print(
            f"{parameter:<25}: {value}"
        )

    print(

        f"\nBest Mean CV ROC-AUC : {best_score:.6f}"

    )

    print(

        f"CV ROC-AUC Std       : {best_score_std:.6f}"

    )

    # ======================================================
    # Save Best Parameters
    # ======================================================

    parameter_report = best_parameters.copy()

    parameter_report["Best_Mean_CV_ROC_AUC"] = best_score

    parameter_report["CV_ROC_AUC_Std"] = best_score_std

    parameter_report["CV_Folds"] = 5

    parameter_report["Optuna_Trials"] = 30

    parameter_report["Random_State"] = 42

    parameter_report = pd.DataFrame(

        [parameter_report]

    )

    parameter_report.to_csv(

        "results/reports/best_lightgbm_parameters.csv",

        index=False

    )

    # ======================================================
    # Save Complete Trial History
    # ======================================================

    trial_history = study.trials_dataframe()

    trial_history.to_csv(

        "results/reports/lightgbm_optuna_trials.csv",

        index=False

    )

    # ======================================================
    # Train Best Model on Full Training Set
    # ======================================================

    print("\nRetraining Optimized LightGBM...")

    optimized_model = optimizer.train_best_model()

    # ======================================================
    # Save Optimized Model
    # ======================================================

    joblib.dump(

        optimized_model,

        "results/models/optimized_lightgbm.pkl"

    )

    # ======================================================
    # Final Report
    # ======================================================

    print("\n" + "=" * 60)

    print("OPTIMIZATION COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/best_lightgbm_parameters.csv"

    )

    print(

        "2. results/reports/lightgbm_optuna_trials.csv"

    )

    print(

        "3. results/models/optimized_lightgbm.pkl"

    )

    print(

        "\nHeld-out test set remains untouched."

    )


if __name__ == "__main__":

    main()