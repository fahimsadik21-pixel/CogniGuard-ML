"""
==========================================================
CogniGuard-ML

Cross-Validated Baseline Runner

Purpose:
Compare baseline machine learning models using
5-fold stratified cross-validation on development data.

The held-out test set remains isolated.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier

from catboost import CatBoostClassifier

from src.validation.cv_model_evaluator import CVModelEvaluator


def main():

    print("=" * 60)

    print("CROSS-VALIDATED BASELINE MODEL EVALUATION")

    print("=" * 60)

    # ======================================================
    # Output Directory
    # ======================================================

    os.makedirs(

        "results/reports",

        exist_ok=True

    )

    # ======================================================
    # Load Development Data Only
    # ======================================================

    print("\nLoading Development Dataset...")

    X_train = pd.read_csv(

        "results/X_train.csv"

    )

    y_train = pd.read_csv(

        "results/y_train.csv"

    ).squeeze("columns")

    print(

        "Development Feature Shape :",

        X_train.shape

    )

    print(

        "Development Target Shape  :",

        y_train.shape

    )

    print(

        "\nHeld-out test data will NOT be accessed."

    )

    # ======================================================
    # Candidate Models
    # ======================================================

    models = {

        "Logistic Regression":
        LogisticRegression(

            class_weight="balanced",

            max_iter=5000,

            solver="liblinear",

            random_state=42

        ),

        "Random Forest":
        RandomForestClassifier(

            n_estimators=200,

            class_weight="balanced",

            random_state=42,

            n_jobs=-1

        ),

        "XGBoost":
        XGBClassifier(

            n_estimators=200,

            learning_rate=0.05,

            max_depth=6,

            subsample=0.8,

            colsample_bytree=0.8,

            eval_metric="logloss",

            random_state=42,

            n_jobs=-1

        ),

        "LightGBM":
        LGBMClassifier(

            n_estimators=200,

            learning_rate=0.05,

            class_weight="balanced",

            random_state=42,

            n_jobs=-1,

            verbosity=-1

        ),

        "CatBoost":
        CatBoostClassifier(

            iterations=200,

            learning_rate=0.05,

            depth=6,

            verbose=False,

            random_seed=42

        )

    }

    # ======================================================
    # Initialize CV Evaluator
    # ======================================================

    evaluator = CVModelEvaluator(

        models=models,

        X_train=X_train,

        y_train=y_train,

        n_splits=5,

        random_state=42

    )

    # ======================================================
    # Evaluate Candidate Models
    # ======================================================

    print("\nStarting 5-Fold Stratified CV...")

    summary, fold_details = (

        evaluator.evaluate_all()

    )

    # ======================================================
    # Save Results
    # ======================================================

    summary.to_csv(

        "results/reports/"
        "cv_baseline_results.csv",

        index=False

    )

    fold_details.to_csv(

        "results/reports/"
        "cv_baseline_fold_results.csv",

        index=False

    )

    # ======================================================
    # Display Summary
    # ======================================================

    print("\n" + "=" * 60)

    print("CROSS-VALIDATED MODEL SUMMARY")

    print("=" * 60)

    display_columns = [

        "Model",

        "Balanced_Accuracy",

        "Precision",

        "Recall",

        "F1",

        "ROC_AUC",

        "MCC",

        "Brier_Score"

    ]

    print(

        summary[

            display_columns

        ].to_string(

            index=False

        )

    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(

        "CV BASELINE EVALUATION COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/"
        "cv_baseline_results.csv"

    )

    print(

        "2. results/reports/"
        "cv_baseline_fold_results.csv"

    )

    print(

        "\nHeld-out test set remains isolated."

    )


if __name__ == "__main__":

    main()