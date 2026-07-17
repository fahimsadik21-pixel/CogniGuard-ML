"""
==========================================================
CogniGuard-ML

Leakage-Resistant Temporal CV Baseline Runner

Purpose:
Evaluate baseline models on the BRFSS 2023 development
cohort using fold-isolated preprocessing and 5-fold
stratified cross-validation.

BRFSS 2024 is never accessed.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier

from catboost import CatBoostClassifier

from src.validation.temporal_cv_evaluator import (
    TemporalCVEvaluator
)


TARGET = "CIMEMLO1"

YEAR_COLUMN = "YEAR"


FEATURES = [

    "_AGE80",

    "SEXVAR",

    "_RACE",

    "MARITAL",

    "EDUCA",

    "INCOME3",

    "EMPLOY1",

    "_BMI5",

    "SMOKE100",

    "ALCDAY4",

    "_TOTINDA",

    "GENHLTH",

    "PHYSHLTH",

    "MENTHLTH",

    "DIABETE4",

    "CHCKDNY2",

    "CVDCRHD4",

    "CVDSTRK3",

    "CHCCOPD3",

    "HAVARTH4"

]


CONTINUOUS_FEATURES = [

    "_AGE80",

    "_BMI5",

    "ALCDAY4",

    "PHYSHLTH",

    "MENTHLTH"

]


CATEGORICAL_FEATURES = [

    feature

    for feature in FEATURES

    if feature not in CONTINUOUS_FEATURES

]


def main():

    print("=" * 60)

    print(

        "LEAKAGE-RESISTANT TEMPORAL CV BASELINE EVALUATION"

    )

    print("=" * 60)

    # ======================================================
    # Output Directory
    # ======================================================

    os.makedirs(

        "results/reports",

        exist_ok=True

    )

    # ======================================================
    # Load Merged Data
    # ======================================================

    print("\nLoading Merged Dataset...")

    dataframe = pd.read_csv(

        "results/merged_dataset.csv",

        usecols=[

            *FEATURES,

            TARGET,

            YEAR_COLUMN

        ]

    )

    # ======================================================
    # Create 2023 Development Cohort Only
    # ======================================================

    development = dataframe[

        (
            dataframe[YEAR_COLUMN] == 2023
        )

        &

        (
            dataframe[TARGET].isin([1, 2])
        )

    ].copy()

    development[TARGET] = development[

        TARGET

    ].map({

        1: 1,

        2: 0

    })

    X = development[

        FEATURES

    ].reset_index(

        drop=True

    )

    y = development[

        TARGET

    ].astype(int).reset_index(

        drop=True

    )

    print(

        "Development Feature Shape :",

        X.shape

    )

    print(

        "Development Target Shape  :",

        y.shape

    )

    print(

        "\nDevelopment Year : BRFSS 2023"

    )

    print(

        "BRFSS 2024 is NOT accessed."

    )

    print(

        "Preprocessing will be fitted "
        "inside each CV fold."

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
    # Initialize Evaluator
    # ======================================================

    evaluator = TemporalCVEvaluator(

        models=models,

        X=X,

        y=y,

        continuous_features=CONTINUOUS_FEATURES,

        categorical_features=CATEGORICAL_FEATURES,

        n_splits=5,

        random_state=42

    )

    # ======================================================
    # Run CV Evaluation
    # ======================================================

    print(

        "\nStarting Fold-Isolated "
        "5-Fold Stratified CV..."

    )

    summary, fold_details = (

        evaluator.evaluate_all()

    )

    # ======================================================
    # Save Results
    # ======================================================

    summary.to_csv(

        "results/reports/"
        "temporal_cv_baseline_results.csv",

        index=False

    )

    fold_details.to_csv(

        "results/reports/"
        "temporal_cv_baseline_fold_results.csv",

        index=False

    )

    # ======================================================
    # Display Summary
    # ======================================================

    print("\n" + "=" * 60)

    print("TEMPORAL CV MODEL SUMMARY")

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

        "TEMPORAL CV BASELINE EVALUATION "
        "COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/"
        "temporal_cv_baseline_results.csv"

    )

    print(

        "2. results/reports/"
        "temporal_cv_baseline_fold_results.csv"

    )

    print(

        "\nBRFSS 2024 remained isolated."

    )

    print(

        "Every CV validation fold was transformed using "
        "preprocessing fitted on its corresponding "
        "training fold only."

    )


if __name__ == "__main__":

    main()