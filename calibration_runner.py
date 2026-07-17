"""
==========================================================
CogniGuard-ML

Cross-Fitted Development Calibration Runner

Purpose:
Perform development-only probability calibration analysis
using BRFSS 2023 out-of-fold predictions.

A sigmoid calibration mapping is evaluated through
cross-fitting. BRFSS 2024 is not accessed.

This analysis does not modify the locked classification
threshold or the primary temporal validation result.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)

from sklearn.model_selection import StratifiedKFold


N_SPLITS = 5

RANDOM_STATE = 42

N_CALIBRATION_BINS = 10


def expected_calibration_error(
    y_true,
    probability,
    n_bins=10
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    probability = np.asarray(
        probability
    ).astype(float)

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )

    bin_ids = np.digitize(
        probability,
        bin_edges[1:-1],
        right=False
    )

    ece = 0.0

    bin_records = []

    total_samples = len(y_true)

    for bin_index in range(n_bins):

        mask = (
            bin_ids == bin_index
        )

        bin_count = int(
            np.sum(mask)
        )

        if bin_count == 0:

            bin_records.append({
                "Bin":
                bin_index + 1,

                "Lower_Bound":
                bin_edges[bin_index],

                "Upper_Bound":
                bin_edges[bin_index + 1],

                "Sample_Count":
                0,

                "Mean_Predicted_Probability":
                np.nan,

                "Observed_Positive_Rate":
                np.nan,

                "Absolute_Calibration_Error":
                np.nan
            })

            continue

        mean_probability = float(
            np.mean(
                probability[mask]
            )
        )

        observed_rate = float(
            np.mean(
                y_true[mask]
            )
        )

        absolute_error = abs(
            mean_probability
            -
            observed_rate
        )

        bin_weight = (
            bin_count
            /
            total_samples
        )

        ece += (
            bin_weight
            *
            absolute_error
        )

        bin_records.append({
            "Bin":
            bin_index + 1,

            "Lower_Bound":
            bin_edges[bin_index],

            "Upper_Bound":
            bin_edges[bin_index + 1],

            "Sample_Count":
            bin_count,

            "Mean_Predicted_Probability":
            mean_probability,

            "Observed_Positive_Rate":
            observed_rate,

            "Absolute_Calibration_Error":
            absolute_error
        })

    bin_dataframe = pd.DataFrame(
        bin_records
    )

    return float(ece), bin_dataframe


def calibration_slope_intercept(
    y_true,
    probability
):

    epsilon = 1e-15

    probability = np.clip(
        probability,
        epsilon,
        1.0 - epsilon
    )

    logit_probability = np.log(
        probability
        /
        (
            1.0 - probability
        )
    ).reshape(-1, 1)

    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000
    )

    model.fit(
        logit_probability,
        y_true
    )

    intercept = float(
        model.intercept_[0]
    )

    slope = float(
        model.coef_[0][0]
    )

    return intercept, slope


def fit_sigmoid_calibrator(
    probability,
    y_true
):

    probability = np.asarray(
        probability
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000
    )

    calibrator.fit(
        probability,
        y_true
    )

    return calibrator


def main():

    print("=" * 60)

    print(
        "CROSS-FITTED DEVELOPMENT CALIBRATION ANALYSIS"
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
    # Load 2023 OOF Predictions
    # ======================================================

    print(
        "\nLoading BRFSS 2023 OOF Predictions..."
    )

    oof_dataframe = pd.read_csv(
        "results/predictions/"
        "temporal_lightgbm_oof_predictions.csv"
    )

    y_true = oof_dataframe[
        "True_Target"
    ].astype(int).to_numpy()

    raw_probability = oof_dataframe[
        "OOF_Probability"
    ].astype(float).to_numpy()

    print(
        "OOF Sample Count :",
        len(y_true)
    )

    print(
        "Development Cohort : BRFSS 2023"
    )

    print(
        "BRFSS 2024 will NOT be accessed."
    )

    # ======================================================
    # Raw Probability Metrics
    # ======================================================

    print(
        "\nEvaluating Raw OOF Probability Calibration..."
    )

    raw_brier = brier_score_loss(
        y_true,
        raw_probability
    )

    raw_log_loss = log_loss(
        y_true,
        raw_probability
    )

    raw_auc = roc_auc_score(
        y_true,
        raw_probability
    )

    raw_ece, raw_bins = (
        expected_calibration_error(
            y_true,
            raw_probability,
            n_bins=N_CALIBRATION_BINS
        )
    )

    (
        raw_calibration_intercept,
        raw_calibration_slope
    ) = calibration_slope_intercept(
        y_true,
        raw_probability
    )

    # ======================================================
    # Cross-Fitted Sigmoid Calibration
    # ======================================================

    print(
        "\nGenerating Cross-Fitted "
        "Sigmoid-Calibrated Probabilities..."
    )

    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    calibrated_probability = np.zeros(
        len(y_true),
        dtype=float
    )

    calibration_fold = np.zeros(
        len(y_true),
        dtype=int
    )

    for fold_number, (
        calibration_train_index,
        calibration_validation_index
    ) in enumerate(
        cross_validator.split(
            raw_probability.reshape(-1, 1),
            y_true
        ),
        start=1
    ):

        train_probability = raw_probability[
            calibration_train_index
        ]

        validation_probability = raw_probability[
            calibration_validation_index
        ]

        y_calibration_train = y_true[
            calibration_train_index
        ]

        calibrator = fit_sigmoid_calibrator(
            probability=train_probability,
            y_true=y_calibration_train
        )

        fold_calibrated_probability = (
            calibrator.predict_proba(
                validation_probability.reshape(-1, 1)
            )[:, 1]
        )

        calibrated_probability[
            calibration_validation_index
        ] = fold_calibrated_probability

        calibration_fold[
            calibration_validation_index
        ] = fold_number

        print(
            f"Calibration Fold "
            f"{fold_number}/{N_SPLITS} completed."
        )

    # ======================================================
    # Verify Cross-Fitted Coverage
    # ======================================================

    if np.any(
        calibration_fold == 0
    ):

        raise RuntimeError(
            "Cross-fitted calibration failed. "
            "Some development records were not assigned "
            "to a calibration validation fold."
        )

    # ======================================================
    # Calibrated Probability Metrics
    # ======================================================

    print(
        "\nEvaluating Cross-Fitted "
        "Calibrated Probabilities..."
    )

    calibrated_brier = brier_score_loss(
        y_true,
        calibrated_probability
    )

    calibrated_log_loss = log_loss(
        y_true,
        calibrated_probability
    )

    calibrated_auc = roc_auc_score(
        y_true,
        calibrated_probability
    )

    calibrated_ece, calibrated_bins = (
        expected_calibration_error(
            y_true,
            calibrated_probability,
            n_bins=N_CALIBRATION_BINS
        )
    )

    (
        calibrated_calibration_intercept,
        calibrated_calibration_slope
    ) = calibration_slope_intercept(
        y_true,
        calibrated_probability
    )

    # ======================================================
    # Calibration Comparison
    # ======================================================

    comparison = pd.DataFrame([
        {
            "Probability_Type":
            "Raw OOF",

            "Brier_Score":
            raw_brier,

            "Log_Loss":
            raw_log_loss,

            "ROC_AUC":
            raw_auc,

            "ECE":
            raw_ece,

            "Calibration_Intercept":
            raw_calibration_intercept,

            "Calibration_Slope":
            raw_calibration_slope
        },
        {
            "Probability_Type":
            "Cross-Fitted Sigmoid Calibrated",

            "Brier_Score":
            calibrated_brier,

            "Log_Loss":
            calibrated_log_loss,

            "ROC_AUC":
            calibrated_auc,

            "ECE":
            calibrated_ece,

            "Calibration_Intercept":
            calibrated_calibration_intercept,

            "Calibration_Slope":
            calibrated_calibration_slope
        }
    ])

    print("\n" + "=" * 60)

    print(
        "DEVELOPMENT CALIBRATION COMPARISON"
    )

    print("=" * 60)

    print(
        comparison.to_string(
            index=False
        )
    )

    # ======================================================
    # Save Cross-Fitted Predictions
    # ======================================================

    calibrated_predictions = pd.DataFrame({
        "Development_Row_Index":
        oof_dataframe[
            "Development_Row_Index"
        ],

        "Model_OOF_Fold":
        oof_dataframe[
            "Fold"
        ],

        "Calibration_Fold":
        calibration_fold,

        "True_Target":
        y_true,

        "Raw_OOF_Probability":
        raw_probability,

        "Cross_Fitted_Calibrated_Probability":
        calibrated_probability
    })

    calibrated_predictions.to_csv(
        "results/predictions/"
        "cross_fitted_calibrated_oof_predictions.csv",
        index=False
    )

    # ======================================================
    # Save Calibration Bin Reports
    # ======================================================

    raw_bins.insert(
        0,
        "Probability_Type",
        "Raw OOF"
    )

    calibrated_bins.insert(
        0,
        "Probability_Type",
        "Cross-Fitted Sigmoid Calibrated"
    )

    calibration_bins = pd.concat(
        [
            raw_bins,
            calibrated_bins
        ],
        ignore_index=True
    )

    calibration_bins.to_csv(
        "results/reports/"
        "development_calibration_bins.csv",
        index=False
    )

    comparison.to_csv(
        "results/reports/"
        "development_calibration_comparison.csv",
        index=False
    )

    # ======================================================
    # Fit Final Development Calibrator
    # ======================================================

    print(
        "\nFitting Final Sigmoid Calibrator "
        "on Complete 2023 OOF Predictions..."
    )

    final_calibrator = fit_sigmoid_calibrator(
        probability=raw_probability,
        y_true=y_true
    )

    joblib.dump(
        {
            "calibration_method":
            "Sigmoid",

            "calibrator":
            final_calibrator,

            "fit_cohort":
            "BRFSS 2023",

            "fit_probability_source":
            "5-Fold OOF",

            "temporal_validation_used_for_selection":
            False,

            "primary_temporal_result_modified":
            False
        },
        "results/models/"
        "development_sigmoid_calibrator.pkl"
    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(
        "DEVELOPMENT CALIBRATION ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print("\nSaved Files")

    print(
        "1. results/predictions/"
        "cross_fitted_calibrated_oof_predictions.csv"
    )

    print(
        "2. results/reports/"
        "development_calibration_bins.csv"
    )

    print(
        "3. results/reports/"
        "development_calibration_comparison.csv"
    )

    print(
        "4. results/models/"
        "development_sigmoid_calibrator.pkl"
    )

    print(
        "\nBRFSS 2024 was NOT accessed."
    )

    print(
        "Locked threshold 0.398 was NOT modified."
    )

    print(
        "Primary temporal validation result was NOT modified."
    )

    print(
        "\nCalibration is treated as a "
        "secondary probability-reliability analysis."
    )


if __name__ == "__main__":

    main()