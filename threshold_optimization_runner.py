"""
==========================================================
CogniGuard-ML

OOF Probability and Threshold Optimization Runner

Purpose:
Generate leakage-resistant out-of-fold probabilities
using BRFSS 2023 only and select a screening threshold
under a pre-specified minimum recall constraint.

BRFSS 2024 remains completely isolated.

Author:
SK Fahim Sadik
==========================================================
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer

from sklearn.metrics import roc_auc_score

from sklearn.model_selection import StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder

from src.optimization.threshold_optimizer import (
    ThresholdOptimizer
)


warnings.filterwarnings(
    "ignore",
    message=(
        "X does not have valid feature names, "
        "but LGBMClassifier was fitted with "
        "feature names"
    )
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


MINIMUM_RECALL = 0.80

N_SPLITS = 5

RANDOM_STATE = 42


def build_preprocessor():

    continuous_pipeline = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )

            )

        ]

    )

    categorical_pipeline = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="most_frequent"
                )

            ),

            (
                "encoder",

                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32
                )

            )

        ]

    )

    return ColumnTransformer(

        transformers=[

            (
                "continuous",

                continuous_pipeline,

                CONTINUOUS_FEATURES

            ),

            (
                "categorical",

                categorical_pipeline,

                CATEGORICAL_FEATURES

            )

        ],

        remainder="drop"

    )


def build_model(parameters):

    return LGBMClassifier(

        objective="binary",

        n_estimators=int(
            parameters["n_estimators"]
        ),

        learning_rate=float(
            parameters["learning_rate"]
        ),

        num_leaves=int(
            parameters["num_leaves"]
        ),

        max_depth=int(
            parameters["max_depth"]
        ),

        min_child_samples=int(
            parameters["min_child_samples"]
        ),

        subsample=float(
            parameters["subsample"]
        ),

        colsample_bytree=float(
            parameters["colsample_bytree"]
        ),

        reg_alpha=float(
            parameters["reg_alpha"]
        ),

        reg_lambda=float(
            parameters["reg_lambda"]
        ),

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=-1,

        verbosity=-1

    )


def build_pipeline(parameters):

    return Pipeline(

        steps=[

            (
                "preprocessor",

                build_preprocessor()

            ),

            (
                "model",

                build_model(parameters)

            )

        ]

    )


def main():

    print("=" * 60)

    print(

        "OOF PROBABILITY AND "
        "THRESHOLD OPTIMIZATION"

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

        "results/predictions",

        exist_ok=True

    )

    os.makedirs(

        "results/models",

        exist_ok=True

    )

    # ======================================================
    # Load Locked Hyperparameters
    # ======================================================

    print(

        "\nLoading Locked Optimized "
        "LightGBM Parameters..."

    )

    parameter_report = pd.read_csv(

        "results/reports/"
        "temporal_best_lightgbm_parameters.csv"

    )

    parameter_names = [

        "n_estimators",

        "learning_rate",

        "num_leaves",

        "max_depth",

        "min_child_samples",

        "subsample",

        "colsample_bytree",

        "reg_alpha",

        "reg_lambda"

    ]

    parameters = {

        parameter:

        parameter_report.loc[
            0,
            parameter
        ]

        for parameter in parameter_names

    }

    print(

        "Optimized parameters loaded successfully."

    )

    # ======================================================
    # Load Raw BRFSS 2023 Cohort
    # ======================================================

    print(

        "\nLoading BRFSS 2023 "
        "Development Cohort..."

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

    # ======================================================
    # Generate OOF Probabilities
    # ======================================================

    print(

        "\nGenerating Fold-Isolated "
        "OOF Probabilities..."

    )

    cross_validator = StratifiedKFold(

        n_splits=N_SPLITS,

        shuffle=True,

        random_state=RANDOM_STATE

    )

    oof_probability = np.zeros(

        len(y),

        dtype=float

    )

    oof_fold = np.zeros(

        len(y),

        dtype=int

    )

    for fold_number, (
        train_index,
        validation_index
    ) in enumerate(

        cross_validator.split(
            X,
            y
        ),

        start=1

    ):

        X_fold_train = X.iloc[

            train_index

        ].copy()

        X_fold_validation = X.iloc[

            validation_index

        ].copy()

        y_fold_train = y.iloc[

            train_index

        ].copy()

        y_fold_validation = y.iloc[

            validation_index

        ].copy()

        pipeline = build_pipeline(

            parameters

        )

        pipeline.fit(

            X_fold_train,

            y_fold_train

        )

        fold_probability = (

            pipeline.predict_proba(

                X_fold_validation

            )[:, 1]

        )

        oof_probability[

            validation_index

        ] = fold_probability

        oof_fold[

            validation_index

        ] = fold_number

        fold_auc = roc_auc_score(

            y_fold_validation,

            fold_probability

        )

        print(

            f"Fold {fold_number}/{N_SPLITS} "
            f"| ROC-AUC: {fold_auc:.6f}"

        )

    # ======================================================
    # Verify OOF Coverage
    # ======================================================

    if np.any(

        oof_fold == 0

    ):

        raise RuntimeError(

            "OOF generation failed. "
            "Some development records were "
            "not assigned to a validation fold."

        )

    overall_oof_auc = roc_auc_score(

        y,

        oof_probability

    )

    print(

        f"\nOverall OOF ROC-AUC : "
        f"{overall_oof_auc:.6f}"

    )

    # ======================================================
    # Save OOF Probabilities
    # ======================================================

    oof_report = pd.DataFrame({

        "Development_Row_Index":
        np.arange(
            len(y)
        ),

        "Fold":
        oof_fold,

        "True_Target":
        y.to_numpy(),

        "OOF_Probability":
        oof_probability

    })

    oof_report.to_csv(

        "results/predictions/"
        "temporal_lightgbm_oof_predictions.csv",

        index=False

    )

    # ======================================================
    # Threshold Optimization
    # ======================================================

    print("\n" + "=" * 60)

    print("THRESHOLD SELECTION POLICY")

    print("=" * 60)

    print(

        f"Minimum Recall Constraint : "
        f"{MINIMUM_RECALL:.2f}"

    )

    print(

        "Primary Objective         : "
        "Maximum F1"

    )

    print(

        "First Tie-Breaker         : "
        "MCC"

    )

    print(

        "Second Tie-Breaker        : "
        "Balanced Accuracy"

    )

    print(

        "Third Tie-Breaker         : "
        "Precision"

    )

    threshold_optimizer = ThresholdOptimizer(

        minimum_recall=MINIMUM_RECALL,

        threshold_start=0.05,

        threshold_end=0.95,

        threshold_step=0.001

    )

    selected_result = (

        threshold_optimizer.optimize(

            y_true=y,

            probability=oof_probability

        )

    )

    threshold_results = (

        threshold_optimizer.get_results()

    )

    selected_threshold = (

        threshold_optimizer
        .get_selected_threshold()

    )

    # ======================================================
    # Save Threshold Reports
    # ======================================================

    threshold_results.to_csv(

        "results/reports/"
        "threshold_search_results.csv",

        index=False

    )

    selected_report = (

        selected_result.to_frame().T

    )

    selected_report[

        "Minimum_Recall_Constraint"

    ] = MINIMUM_RECALL

    selected_report[

        "Selection_Primary_Objective"

    ] = "F1"

    selected_report[

        "Selection_Tie_Breaker_1"

    ] = "MCC"

    selected_report[

        "Selection_Tie_Breaker_2"

    ] = "Balanced_Accuracy"

    selected_report[

        "Selection_Tie_Breaker_3"

    ] = "Precision"

    selected_report[

        "Development_Cohort"

    ] = "BRFSS 2023"

    selected_report[

        "Probability_Source"

    ] = "5-Fold OOF"

    selected_report[

        "Temporal_Validation_Accessed"

    ] = False

    selected_report.to_csv(

        "results/reports/"
        "selected_threshold.csv",

        index=False

    )

    joblib.dump(

        {

            "threshold":
            selected_threshold,

            "minimum_recall":
            MINIMUM_RECALL,

            "selection_objective":
            "F1",

            "development_cohort":
            "BRFSS 2023",

            "probability_source":
            "5-Fold OOF"

        },

        "results/models/"
        "locked_threshold.pkl"

    )

    # ======================================================
    # Display Selected Threshold
    # ======================================================

    print("\n" + "=" * 60)

    print("SELECTED DEVELOPMENT THRESHOLD")

    print("=" * 60)

    print(

        f"\nThreshold          : "
        f"{selected_threshold:.3f}"

    )

    print(

        f"Accuracy           : "
        f"{selected_result['Accuracy']:.4f}"

    )

    print(

        f"Balanced Accuracy  : "
        f"{selected_result['Balanced_Accuracy']:.4f}"

    )

    print(

        f"Precision          : "
        f"{selected_result['Precision']:.4f}"

    )

    print(

        f"Recall             : "
        f"{selected_result['Recall']:.4f}"

    )

    print(

        f"Specificity        : "
        f"{selected_result['Specificity']:.4f}"

    )

    print(

        f"NPV                : "
        f"{selected_result['Negative_Predictive_Value']:.4f}"

    )

    print(

        f"F1                 : "
        f"{selected_result['F1']:.4f}"

    )

    print(

        f"MCC                : "
        f"{selected_result['MCC']:.4f}"

    )

    print(

        "\nConfusion Matrix Components"

    )

    print(

        "TN :",

        int(
            selected_result["True_Negative"]
        )

    )

    print(

        "FP :",

        int(
            selected_result["False_Positive"]
        )

    )

    print(

        "FN :",

        int(
            selected_result["False_Negative"]
        )

    )

    print(

        "TP :",

        int(
            selected_result["True_Positive"]
        )

    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(

        "OOF THRESHOLD OPTIMIZATION "
        "COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/predictions/"
        "temporal_lightgbm_oof_predictions.csv"

    )

    print(

        "2. results/reports/"
        "threshold_search_results.csv"

    )

    print(

        "3. results/reports/"
        "selected_threshold.csv"

    )

    print(

        "4. results/models/"
        "locked_threshold.pkl"

    )

    print(

        "\nBRFSS 2024 remained isolated."

    )

    print(

        "The selected threshold is now LOCKED "
        "before temporal validation."

    )


if __name__ == "__main__":

    main()