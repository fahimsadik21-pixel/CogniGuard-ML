"""
==========================================================
CogniGuard-ML

Baseline Runner

Purpose:
Train and evaluate CatBoost baseline model.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd

from src.training.baseline_models import BaselineModels
from src.training.results_manager import ResultsManager


def main():

    print("=" * 60)
    print("BASELINE MODEL")
    print("=" * 60)

    X_train = pd.read_csv("results/X_train.csv")
    X_test = pd.read_csv("results/X_test.csv")

    y_train = pd.read_csv(
        "results/y_train.csv"
    ).squeeze("columns")

    y_test = pd.read_csv(
        "results/y_test.csv"
    ).squeeze("columns")

    trainer = BaselineModels(
        X_train,
        X_test,
        y_train,
        y_test
    )

    model, results, matrix = trainer.catboost()

    print("\nMODEL PERFORMANCE")
    print("=" * 60)

    for metric, value in results.items():

        print(f"{metric:<22}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print("=" * 60)

    print(matrix)

    manager = ResultsManager()

    manager.save(
        "CatBoost",
        results
    )

    print("\nCatBoost Evaluation Completed Successfully.")


if __name__ == "__main__":
    main()