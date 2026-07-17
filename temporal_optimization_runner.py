"""
==========================================================
CogniGuard-ML

Temporal Optimization Runner

Purpose:
Optimize the AutoML-selected LightGBM model using
fold-isolated preprocessing and BRFSS 2023 data only.

BRFSS 2024 remains completely isolated.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import pandas as pd

from src.optimization.temporal_lightgbm_optimizer import (
    TemporalLightGBMOptimizer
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

        "TEMPORAL LIGHTGBM "
        "HYPERPARAMETER OPTIMIZATION"

    )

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
    # Verify AutoML Selection
    # ======================================================

    print("\nVerifying AutoML-Selected Model...")

    automl_results = pd.read_csv(

        "results/reports/"
        "temporal_cv_baseline_results.csv"

    )

    ranking = automl_results.sort_values(

        by=[

            "F1",

            "MCC",

            "ROC_AUC",

            "Recall"

        ],

        ascending=[

            False,

            False,

            False,

            False

        ]

    ).reset_index(

        drop=True

    )

    selected_model = ranking.loc[

        0,

        "Model"

    ]

    print(

        "AutoML-Selected Model :",

        selected_model

    )

    if selected_model != "LightGBM":

        raise RuntimeError(

            "Temporal AutoML did not select LightGBM. "
            "Optimization stopped to prevent model-family "
            "selection override."

        )

    # ======================================================
    # Load 2023 Raw Development Cohort
    # ======================================================

    print(

        "\nLoading BRFSS 2023 Development Cohort..."

    )

    dataframe = pd.read_csv(

        "results/merged_dataset.csv",

        usecols=[

            *FEATURES,

            TARGET,

            YEAR_COLUMN

        ]

    )

    development = dataframe[

        (
            dataframe[YEAR_COLUMN] == 2023
        )

        &

        (
            dataframe[TARGET].isin(
                [1, 2]
            )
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

        "\nBRFSS 2024 will NOT be accessed."

    )

    print(

        "Preprocessing will be fitted "
        "inside every optimization fold."

    )

    # ======================================================
    # Initialize Optimizer
    # ======================================================

    optimizer = TemporalLightGBMOptimizer(

        X=X,

        y=y,

        continuous_features=CONTINUOUS_FEATURES,

        categorical_features=CATEGORICAL_FEATURES,

        n_splits=5,

        random_state=42

    )

    # ======================================================
    # Run Optimization
    # ======================================================

    print("\nStarting Optuna Optimization...")

    print(

        "Cross-Validation       : "
        "5-Fold Stratified CV"

    )

    print(

        "Preprocessing          : "
        "Fold-Isolated"

    )

    print(

        "Optimization Metric    : ROC-AUC"

    )

    print(

        "Number of Trials       : 30"

    )

    study = optimizer.optimize(

        n_trials=30

    )

    # ======================================================
    # Best Results
    # ======================================================

    best_parameters = (

        optimizer.get_best_parameters()

    )

    best_score = (

        optimizer.get_best_score()

    )

    best_score_std = (

        optimizer.get_best_score_std()

    )

    print("\n" + "=" * 60)

    print("BEST TEMPORAL OPTIMIZATION RESULT")

    print("=" * 60)

    print("\nBest Parameters")

    for parameter, value in (

        best_parameters.items()

    ):

        print(

            f"{parameter:<25}: {value}"

        )

    print(

        f"\nBest Mean CV ROC-AUC : "
        f"{best_score:.6f}"

    )

    print(

        f"CV ROC-AUC Std       : "
        f"{best_score_std:.6f}"

    )

    # ======================================================
    # Save Parameter Report
    # ======================================================

    report = best_parameters.copy()

    report[

        "Best_Mean_CV_ROC_AUC"

    ] = best_score

    report[

        "CV_ROC_AUC_Std"

    ] = best_score_std

    report["CV_Folds"] = 5

    report["Optuna_Trials"] = 30

    report["Random_State"] = 42

    report[

        "Development_Cohort"

    ] = "BRFSS 2023"

    report[

        "Preprocessing"

    ] = "Fold-Isolated"

    report[

        "Temporal_Validation_Accessed"

    ] = False

    pd.DataFrame(

        [report]

    ).to_csv(

        "results/reports/"
        "temporal_best_lightgbm_parameters.csv",

        index=False

    )

    # ======================================================
    # Save Trial History
    # ======================================================

    study.trials_dataframe().to_csv(

        "results/reports/"
        "temporal_lightgbm_optuna_trials.csv",

        index=False

    )

    # ======================================================
    # Fit Final Development Pipeline
    # ======================================================

    print(

        "\nFitting optimized pipeline on "
        "complete BRFSS 2023 development cohort..."

    )

    optimized_pipeline = (

        optimizer.train_best_pipeline()

    )

    # ======================================================
    # Save Pipeline
    # ======================================================

    joblib.dump(

        optimized_pipeline,

        "results/models/"
        "temporal_optimized_lightgbm_pipeline.pkl"

    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(

        "TEMPORAL OPTIMIZATION "
        "COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/"
        "temporal_best_lightgbm_parameters.csv"

    )

    print(

        "2. results/reports/"
        "temporal_lightgbm_optuna_trials.csv"

    )

    print(

        "3. results/models/"
        "temporal_optimized_lightgbm_pipeline.pkl"

    )

    print(

        "\nBRFSS 2024 remained isolated."

    )


if __name__ == "__main__":

    main()