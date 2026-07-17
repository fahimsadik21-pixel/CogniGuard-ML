"""
==========================================================
CogniGuard-ML

Locked Temporal Validation Runner

Purpose:
Perform one-shot temporal validation of the locked
CogniGuard-ML LightGBM pipeline and locked classification
threshold using BRFSS 2024.

The model architecture, optimized hyperparameters, feature
set, preprocessing strategy, and operating threshold were
determined using BRFSS 2023 only.

No model selection, hyperparameter optimization, threshold
optimization, or preprocessing fitting is performed on the
BRFSS 2024 temporal validation cohort.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    cohen_kappa_score,
    brier_score_loss,
    confusion_matrix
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


def calculate_metrics(
    y_true,
    probability,
    prediction
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    negative_predictive_value = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else 0.0
    )

    positive_prevalence = np.mean(
        y_true
    )

    predicted_positive_rate = np.mean(
        prediction
    )

    return {
        "Accuracy":
        accuracy_score(
            y_true,
            prediction
        ),

        "Balanced_Accuracy":
        balanced_accuracy_score(
            y_true,
            prediction
        ),

        "Precision":
        precision_score(
            y_true,
            prediction,
            zero_division=0
        ),

        "Recall":
        recall_score(
            y_true,
            prediction,
            zero_division=0
        ),

        "Specificity":
        specificity,

        "Negative_Predictive_Value":
        negative_predictive_value,

        "F1":
        f1_score(
            y_true,
            prediction,
            zero_division=0
        ),

        "ROC_AUC":
        roc_auc_score(
            y_true,
            probability
        ),

        "MCC":
        matthews_corrcoef(
            y_true,
            prediction
        ),

        "Cohen_Kappa":
        cohen_kappa_score(
            y_true,
            prediction
        ),

        "Brier_Score":
        brier_score_loss(
            y_true,
            probability
        ),

        "Observed_Positive_Prevalence":
        positive_prevalence,

        "Predicted_Positive_Rate":
        predicted_positive_rate,

        "True_Negative":
        int(tn),

        "False_Positive":
        int(fp),

        "False_Negative":
        int(fn),

        "True_Positive":
        int(tp)
    }


def main():

    print("=" * 60)

    print(
        "LOCKED BRFSS 2024 TEMPORAL VALIDATION"
    )

    print("=" * 60)

    os.makedirs(
        "results/reports",
        exist_ok=True
    )

    os.makedirs(
        "results/predictions",
        exist_ok=True
    )

    # ======================================================
    # Load Locked Pipeline
    # ======================================================

    print(
        "\nLoading Locked Optimized Pipeline..."
    )

    pipeline = joblib.load(
        "results/models/"
        "temporal_optimized_lightgbm_pipeline.pkl"
    )

    print(
        "Locked optimized pipeline loaded."
    )

    # ======================================================
    # Load Locked Threshold
    # ======================================================

    print(
        "\nLoading Locked Development Threshold..."
    )

    threshold_artifact = joblib.load(
        "results/models/"
        "locked_threshold.pkl"
    )

    locked_threshold = float(
        threshold_artifact["threshold"]
    )

    print(
        f"Locked Threshold : "
        f"{locked_threshold:.3f}"
    )

    print(
        "Threshold Source : BRFSS 2023 5-Fold OOF"
    )

    # ======================================================
    # Load BRFSS 2024 Temporal Cohort
    # ======================================================

    print(
        "\nLoading BRFSS 2024 "
        "Temporal Validation Cohort..."
    )

    dataframe = pd.read_csv(
        "results/merged_dataset.csv",
        usecols=[
            *FEATURES,
            TARGET,
            YEAR_COLUMN
        ]
    )

    temporal = dataframe[
        (
            dataframe[YEAR_COLUMN] == 2024
        )
        &
        (
            dataframe[TARGET].isin(
                [1, 2]
            )
        )
    ].copy()

    temporal[TARGET] = temporal[
        TARGET
    ].map({
        1: 1,
        2: 0
    })

    X_temporal = temporal[
        FEATURES
    ].reset_index(
        drop=True
    )

    y_temporal = temporal[
        TARGET
    ].astype(int).reset_index(
        drop=True
    )

    print(
        "Temporal Feature Shape :",
        X_temporal.shape
    )

    print(
        "Temporal Target Shape  :",
        y_temporal.shape
    )

    print(
        "\nTemporal Target Distribution"
    )

    print(
        y_temporal.value_counts().sort_index()
    )

    print(
        "\nObserved Positive Prevalence : "
        f"{y_temporal.mean():.6f}"
    )

    # ======================================================
    # One-Shot Temporal Prediction
    # ======================================================

    print(
        "\nRunning One-Shot Temporal Prediction..."
    )

    temporal_probability = (
        pipeline.predict_proba(
            X_temporal
        )[:, 1]
    )

    temporal_prediction = (
        temporal_probability
        >=
        locked_threshold
    ).astype(int)

    # ======================================================
    # Evaluate
    # ======================================================

    print(
        "\nEvaluating Locked Model and Threshold..."
    )

    metrics = calculate_metrics(
        y_true=y_temporal,
        probability=temporal_probability,
        prediction=temporal_prediction
    )

    # ======================================================
    # Display Performance
    # ======================================================

    print("\n" + "=" * 60)

    print(
        "BRFSS 2024 TEMPORAL VALIDATION PERFORMANCE"
    )

    print("=" * 60)

    metric_order = [
        "Accuracy",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "ROC_AUC",
        "MCC",
        "Cohen_Kappa",
        "Brier_Score",
        "Observed_Positive_Prevalence",
        "Predicted_Positive_Rate"
    ]

    for metric in metric_order:

        print(
            f"{metric:<30}: "
            f"{metrics[metric]:.4f}"
        )

    print(
        "\nCONFUSION MATRIX"
    )

    print("=" * 60)

    confusion = np.array([
        [
            metrics["True_Negative"],
            metrics["False_Positive"]
        ],
        [
            metrics["False_Negative"],
            metrics["True_Positive"]
        ]
    ])

    print(confusion)

    # ======================================================
    # Load Development Threshold Result
    # ======================================================

    print("\n" + "=" * 60)

    print(
        "DEVELOPMENT OOF VS TEMPORAL VALIDATION"
    )

    print("=" * 60)

    development_report = pd.read_csv(
        "results/reports/"
        "selected_threshold.csv"
    )

    comparison_metrics = [
        "Accuracy",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "MCC"
    ]

    comparison_rows = []

    for metric in comparison_metrics:

        development_value = float(
            development_report.loc[
                0,
                metric
            ]
        )

        temporal_value = float(
            metrics[metric]
        )

        difference = (
            temporal_value
            -
            development_value
        )

        comparison_rows.append({
            "Metric":
            metric,

            "Development_OOF":
            development_value,

            "Temporal_2024":
            temporal_value,

            "Difference":
            difference
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    # ======================================================
    # Save Temporal Predictions
    # ======================================================

    prediction_report = pd.DataFrame({
        "Temporal_Row_Index":
        np.arange(
            len(y_temporal)
        ),

        "True_Target":
        y_temporal.to_numpy(),

        "Predicted_Probability":
        temporal_probability,

        "Locked_Threshold":
        locked_threshold,

        "Predicted_Class":
        temporal_prediction
    })

    prediction_report.to_csv(
        "results/predictions/"
        "brfss_2024_temporal_predictions.csv",
        index=False
    )

    # ======================================================
    # Save Performance Report
    # ======================================================

    performance_report = pd.DataFrame([
        {
            "Validation_Cohort":
            "BRFSS 2024",

            "Development_Cohort":
            "BRFSS 2023",

            "Model":
            "Optimized LightGBM",

            "Threshold":
            locked_threshold,

            "Threshold_Source":
            "BRFSS 2023 5-Fold OOF",

            "Threshold_Modified_On_2024":
            False,

            **metrics
        }
    ])

    performance_report.to_csv(
        "results/reports/"
        "temporal_validation_results.csv",
        index=False
    )

    comparison.to_csv(
        "results/reports/"
        "development_vs_temporal_comparison.csv",
        index=False
    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(
        "TEMPORAL VALIDATION COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        "\nSaved Files"
    )

    print(
        "1. results/predictions/"
        "brfss_2024_temporal_predictions.csv"
    )

    print(
        "2. results/reports/"
        "temporal_validation_results.csv"
    )

    print(
        "3. results/reports/"
        "development_vs_temporal_comparison.csv"
    )

    print(
        "\nModel parameters were NOT modified."
    )

    print(
        "The classification threshold was NOT modified."
    )

    print(
        "No preprocessing component was fitted on BRFSS 2024."
    )

    print(
        "\nBRFSS 2024 temporal validation is complete."
    )


if __name__ == "__main__":

    main()