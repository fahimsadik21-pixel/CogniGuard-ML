"""
============================================================
CogniGuard-ML
Subgroup Reliability and Bootstrap Uncertainty Audit
============================================================

Purpose
-------
Quantify uncertainty around locked BRFSS 2024 temporal subgroup
performance and distinguish adequately supported subgroups from
sparse subgroups.

Important
---------
- The locked model is NOT retrained.
- Preprocessing is NOT refitted.
- The locked threshold is NOT modified.
- No subgroup-specific optimization is performed.
- Existing locked BRFSS 2024 subgroup predictions are reused.
- Sparse subgroups are retained and reported.
============================================================
"""

import os

import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PREDICTION_PATH = (
    "results/subgroup/"
    "brfss_2024_subgroup_predictions.csv"
)

INPUT_SUBGROUP_RESULTS_PATH = (
    "results/subgroup/"
    "subgroup_performance_results.csv"
)

OUTPUT_DIRECTORY = (
    "results/subgroup"
)

RANDOM_STATE = 42

BOOTSTRAP_REPETITIONS = 1000

CONFIDENCE_LEVEL = 0.95

MINIMUM_SUBGROUP_SIZE = 500

MINIMUM_POSITIVE_EVENTS = 50

MINIMUM_NEGATIVE_EVENTS = 50


BOOTSTRAP_METRICS = [
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "Negative_Predictive_Value",
    "F1",
    "ROC_AUC",
    "MCC"
]


GROUP_CONFIGURATIONS = [
    {
        "Subgroup_Type": "Age",
        "Group_Column": "Age_Group"
    },
    {
        "Subgroup_Type": "Sex",
        "Group_Column": "Sex_Group"
    },
    {
        "Subgroup_Type": "Race/Ethnicity",
        "Group_Column": "Race_Group"
    }
]


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    predictions
):

    y_true = np.asarray(
        y_true,
        dtype=int
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=int
    )

    confusion = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = confusion.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    negative_predictive_value = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else np.nan
    )

    if len(
        np.unique(
            y_true
        )
    ) == 2:

        roc_auc = roc_auc_score(
            y_true,
            probabilities
        )

    else:

        roc_auc = np.nan

    return {
        "Balanced_Accuracy":
        balanced_accuracy_score(
            y_true,
            predictions
        ),

        "Precision":
        precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall":
        recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Specificity":
        specificity,

        "Negative_Predictive_Value":
        negative_predictive_value,

        "F1":
        f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "ROC_AUC":
        roc_auc,

        "MCC":
        matthews_corrcoef(
            y_true,
            predictions
        )
    }


# ============================================================
# RELIABILITY CLASSIFICATION
# ============================================================

def classify_reliability(
    sample_size,
    positive_count,
    negative_count
):

    sample_size_flag = (
        sample_size
        >=
        MINIMUM_SUBGROUP_SIZE
    )

    positive_event_flag = (
        positive_count
        >=
        MINIMUM_POSITIVE_EVENTS
    )

    negative_event_flag = (
        negative_count
        >=
        MINIMUM_NEGATIVE_EVENTS
    )

    adequately_supported = (
        sample_size_flag
        and
        positive_event_flag
        and
        negative_event_flag
    )

    if adequately_supported:

        reliability_status = (
            "Adequately Supported"
        )

        interpretation_status = (
            "Primary subgroup robustness interpretation"
        )

    else:

        reliability_status = (
            "Sparse Subgroup"
        )

        interpretation_status = (
            "Descriptive only; interpret with caution"
        )

    return {
        "Meets_Minimum_Sample_Size":
        sample_size_flag,

        "Meets_Minimum_Positive_Events":
        positive_event_flag,

        "Meets_Minimum_Negative_Events":
        negative_event_flag,

        "Adequately_Supported":
        adequately_supported,

        "Reliability_Status":
        reliability_status,

        "Interpretation_Status":
        interpretation_status
    }


# ============================================================
# STRATIFIED BOOTSTRAP INDEX GENERATOR
# ============================================================

def generate_stratified_bootstrap_indices(
    y_true,
    random_generator
):

    y_true = np.asarray(
        y_true,
        dtype=int
    )

    negative_indices = np.flatnonzero(
        y_true == 0
    )

    positive_indices = np.flatnonzero(
        y_true == 1
    )

    sampled_negative_indices = (
        random_generator.choice(
            negative_indices,
            size=len(negative_indices),
            replace=True
        )
    )

    sampled_positive_indices = (
        random_generator.choice(
            positive_indices,
            size=len(positive_indices),
            replace=True
        )
    )

    bootstrap_indices = np.concatenate(
        [
            sampled_negative_indices,
            sampled_positive_indices
        ]
    )

    random_generator.shuffle(
        bootstrap_indices
    )

    return bootstrap_indices


# ============================================================
# BOOTSTRAP SUBGROUP
# ============================================================

def bootstrap_subgroup(
    subgroup_dataframe,
    subgroup_seed
):

    y_true = subgroup_dataframe[
        "True_Target"
    ].to_numpy(
        dtype=int
    )

    probabilities = subgroup_dataframe[
        "Probability"
    ].to_numpy(
        dtype=float
    )

    predictions = subgroup_dataframe[
        "Prediction"
    ].to_numpy(
        dtype=int
    )

    positive_count = int(
        np.sum(
            y_true == 1
        )
    )

    negative_count = int(
        np.sum(
            y_true == 0
        )
    )

    if (
        positive_count == 0
        or
        negative_count == 0
    ):

        raise RuntimeError(
            "Bootstrap subgroup must contain "
            "both target classes."
        )

    random_generator = np.random.RandomState(
        subgroup_seed
    )

    bootstrap_records = []

    for bootstrap_iteration in range(
        1,
        BOOTSTRAP_REPETITIONS + 1
    ):

        bootstrap_indices = (
            generate_stratified_bootstrap_indices(
                y_true=y_true,
                random_generator=random_generator
            )
        )

        bootstrap_metrics = calculate_metrics(
            y_true=y_true[
                bootstrap_indices
            ],
            probabilities=probabilities[
                bootstrap_indices
            ],
            predictions=predictions[
                bootstrap_indices
            ]
        )

        bootstrap_records.append(
            {
                "Bootstrap_Iteration":
                bootstrap_iteration,

                **bootstrap_metrics
            }
        )

    return pd.DataFrame(
        bootstrap_records
    )


# ============================================================
# CONFIDENCE INTERVAL CALCULATION
# ============================================================

def calculate_confidence_intervals(
    point_metrics,
    bootstrap_results
):

    alpha = (
        1.0
        -
        CONFIDENCE_LEVEL
    )

    lower_percentile = (
        100.0
        *
        alpha
        /
        2.0
    )

    upper_percentile = (
        100.0
        *
        (
            1.0
            -
            alpha / 2.0
        )
    )

    interval_records = []

    for metric in BOOTSTRAP_METRICS:

        metric_values = bootstrap_results[
            metric
        ].to_numpy(
            dtype=float
        )

        metric_values = metric_values[
            np.isfinite(
                metric_values
            )
        ]

        if len(metric_values) == 0:

            lower_bound = np.nan
            upper_bound = np.nan
            bootstrap_standard_error = np.nan

        else:

            lower_bound = float(
                np.percentile(
                    metric_values,
                    lower_percentile
                )
            )

            upper_bound = float(
                np.percentile(
                    metric_values,
                    upper_percentile
                )
            )

            bootstrap_standard_error = float(
                np.std(
                    metric_values,
                    ddof=1
                )
            )

        point_estimate = float(
            point_metrics[
                metric
            ]
        )

        confidence_interval_width = (
            upper_bound
            -
            lower_bound
            if (
                np.isfinite(
                    lower_bound
                )
                and
                np.isfinite(
                    upper_bound
                )
            )
            else np.nan
        )

        interval_records.append(
            {
                "Metric":
                metric,

                "Point_Estimate":
                point_estimate,

                "CI_Lower":
                lower_bound,

                "CI_Upper":
                upper_bound,

                "CI_Width":
                confidence_interval_width,

                "Bootstrap_Standard_Error":
                bootstrap_standard_error
            }
        )

    return interval_records


# ============================================================
# ROBUST HETEROGENEITY ANALYSIS
# ============================================================

def calculate_supported_heterogeneity(
    confidence_interval_results
):

    supported_results = (
        confidence_interval_results[
            confidence_interval_results[
                "Adequately_Supported"
            ]
            ==
            True
        ]
        .copy()
    )

    heterogeneity_records = []

    subgroup_types = supported_results[
        "Subgroup_Type"
    ].unique()

    for subgroup_type in subgroup_types:

        subgroup_type_data = supported_results[
            supported_results[
                "Subgroup_Type"
            ]
            ==
            subgroup_type
        ]

        for metric in BOOTSTRAP_METRICS:

            metric_data = subgroup_type_data[
                subgroup_type_data[
                    "Metric"
                ]
                ==
                metric
            ].copy()

            metric_data = metric_data.dropna(
                subset=[
                    "Point_Estimate"
                ]
            )

            supported_group_count = len(
                metric_data
            )

            if supported_group_count < 2:

                continue

            minimum_index = metric_data[
                "Point_Estimate"
            ].idxmin()

            maximum_index = metric_data[
                "Point_Estimate"
            ].idxmax()

            minimum_group = (
                metric_data.loc[
                    minimum_index,
                    "Subgroup"
                ]
            )

            maximum_group = (
                metric_data.loc[
                    maximum_index,
                    "Subgroup"
                ]
            )

            minimum_value = float(
                metric_data.loc[
                    minimum_index,
                    "Point_Estimate"
                ]
            )

            maximum_value = float(
                metric_data.loc[
                    maximum_index,
                    "Point_Estimate"
                ]
            )

            absolute_range = (
                maximum_value
                -
                minimum_value
            )

            heterogeneity_records.append(
                {
                    "Subgroup_Type":
                    subgroup_type,

                    "Metric":
                    metric,

                    "Supported_Group_Count":
                    supported_group_count,

                    "Minimum_Group":
                    minimum_group,

                    "Minimum_Value":
                    minimum_value,

                    "Maximum_Group":
                    maximum_group,

                    "Maximum_Value":
                    maximum_value,

                    "Absolute_Range":
                    absolute_range
                }
            )

    return pd.DataFrame(
        heterogeneity_records
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "COGNIGUARD-ML SUBGROUP UNCERTAINTY AUDIT"
    )

    print("=" * 60)

    os.makedirs(
        OUTPUT_DIRECTORY,
        exist_ok=True
    )

    # ========================================================
    # LOAD EXISTING LOCKED TEMPORAL PREDICTIONS
    # ========================================================

    print(
        "\nLoading Locked BRFSS 2024 "
        "Subgroup Predictions..."
    )

    audit_dataframe = pd.read_csv(
        INPUT_PREDICTION_PATH
    )

    required_prediction_columns = [
        "True_Target",
        "Probability",
        "Prediction",
        "Age_Group",
        "Sex_Group",
        "Race_Group"
    ]

    missing_prediction_columns = [
        column
        for column in required_prediction_columns
        if column not in audit_dataframe.columns
    ]

    if missing_prediction_columns:

        raise RuntimeError(
            "Missing required prediction columns: "
            f"{missing_prediction_columns}"
        )

    print(
        "Prediction Dataset Shape :",
        audit_dataframe.shape
    )

    print(
        "Existing locked predictions will be reused."
    )

    # ========================================================
    # LOAD EXISTING SUBGROUP RESULTS
    # ========================================================

    print(
        "\nLoading Existing Subgroup Performance Results..."
    )

    subgroup_results = pd.read_csv(
        INPUT_SUBGROUP_RESULTS_PATH
    )

    print(
        "Subgroup Result Shape :",
        subgroup_results.shape
    )

    # ========================================================
    # AUDIT CONFIGURATION
    # ========================================================

    print("\nReliability Policy")

    print("=" * 60)

    print(
        "Minimum Subgroup Size     :",
        MINIMUM_SUBGROUP_SIZE
    )

    print(
        "Minimum Positive Events   :",
        MINIMUM_POSITIVE_EVENTS
    )

    print(
        "Minimum Negative Events   :",
        MINIMUM_NEGATIVE_EVENTS
    )

    print(
        "Bootstrap Repetitions     :",
        BOOTSTRAP_REPETITIONS
    )

    print(
        "Confidence Level          :",
        f"{CONFIDENCE_LEVEL:.0%}"
    )

    print(
        "Bootstrap Strategy        : "
        "Within-Subgroup Stratified Bootstrap"
    )

    # ========================================================
    # SUBGROUP BOOTSTRAP
    # ========================================================

    confidence_interval_records = []

    bootstrap_summary_records = []

    subgroup_counter = 0

    for group_configuration in GROUP_CONFIGURATIONS:

        subgroup_type = group_configuration[
            "Subgroup_Type"
        ]

        group_column = group_configuration[
            "Group_Column"
        ]

        print("\n" + "=" * 60)

        print(
            f"{subgroup_type.upper()} UNCERTAINTY ANALYSIS"
        )

        print("=" * 60)

        group_values = (
            audit_dataframe[
                group_column
            ]
            .dropna()
            .unique()
            .tolist()
        )

        group_values = sorted(
            group_values,
            key=str
        )

        for group_value in group_values:

            subgroup_counter += 1

            subgroup_name = str(
                group_value
            )

            subgroup_dataframe = (
                audit_dataframe[
                    audit_dataframe[
                        group_column
                    ]
                    ==
                    group_value
                ]
                .copy()
                .reset_index(
                    drop=True
                )
            )

            sample_size = len(
                subgroup_dataframe
            )

            positive_count = int(
                np.sum(
                    subgroup_dataframe[
                        "True_Target"
                    ]
                    ==
                    1
                )
            )

            negative_count = int(
                np.sum(
                    subgroup_dataframe[
                        "True_Target"
                    ]
                    ==
                    0
                )
            )

            reliability = classify_reliability(
                sample_size=sample_size,
                positive_count=positive_count,
                negative_count=negative_count
            )

            print(
                f"\n{subgroup_type} | {subgroup_name}"
            )

            print(
                f"N={sample_size} | "
                f"Positive={positive_count} | "
                f"Negative={negative_count}"
            )

            print(
                "Reliability Status :",
                reliability[
                    "Reliability_Status"
                ]
            )

            point_metrics = calculate_metrics(
                y_true=subgroup_dataframe[
                    "True_Target"
                ],
                probabilities=subgroup_dataframe[
                    "Probability"
                ],
                predictions=subgroup_dataframe[
                    "Prediction"
                ]
            )

            if (
                positive_count > 0
                and
                negative_count > 0
            ):

                subgroup_seed = (
                    RANDOM_STATE
                    +
                    subgroup_counter
                    *
                    1009
                )

                bootstrap_results = bootstrap_subgroup(
                    subgroup_dataframe=subgroup_dataframe,
                    subgroup_seed=subgroup_seed
                )

                interval_records = (
                    calculate_confidence_intervals(
                        point_metrics=point_metrics,
                        bootstrap_results=bootstrap_results
                    )
                )

                for interval_record in interval_records:

                    confidence_interval_records.append(
                        {
                            "Subgroup_Type":
                            subgroup_type,

                            "Subgroup":
                            subgroup_name,

                            "Sample_Size":
                            sample_size,

                            "Positive_Count":
                            positive_count,

                            "Negative_Count":
                            negative_count,

                            **reliability,

                            **interval_record
                        }
                    )

                bootstrap_summary_records.append(
                    {
                        "Subgroup_Type":
                        subgroup_type,

                        "Subgroup":
                        subgroup_name,

                        "Sample_Size":
                        sample_size,

                        "Positive_Count":
                        positive_count,

                        "Negative_Count":
                        negative_count,

                        "Bootstrap_Repetitions":
                        BOOTSTRAP_REPETITIONS,

                        "Bootstrap_Completed":
                        True,

                        **reliability
                    }
                )

                print(
                    "Bootstrap completed successfully."
                )

            else:

                print(
                    "Bootstrap skipped because both "
                    "target classes are not available."
                )

                for metric in BOOTSTRAP_METRICS:

                    confidence_interval_records.append(
                        {
                            "Subgroup_Type":
                            subgroup_type,

                            "Subgroup":
                            subgroup_name,

                            "Sample_Size":
                            sample_size,

                            "Positive_Count":
                            positive_count,

                            "Negative_Count":
                            negative_count,

                            **reliability,

                            "Metric":
                            metric,

                            "Point_Estimate":
                            point_metrics[
                                metric
                            ],

                            "CI_Lower":
                            np.nan,

                            "CI_Upper":
                            np.nan,

                            "CI_Width":
                            np.nan,

                            "Bootstrap_Standard_Error":
                            np.nan
                        }
                    )

                bootstrap_summary_records.append(
                    {
                        "Subgroup_Type":
                        subgroup_type,

                        "Subgroup":
                        subgroup_name,

                        "Sample_Size":
                        sample_size,

                        "Positive_Count":
                        positive_count,

                        "Negative_Count":
                        negative_count,

                        "Bootstrap_Repetitions":
                        0,

                        "Bootstrap_Completed":
                        False,

                        **reliability
                    }
                )

    # ========================================================
    # CREATE RESULT TABLES
    # ========================================================

    confidence_interval_results = pd.DataFrame(
        confidence_interval_records
    )

    bootstrap_summary = pd.DataFrame(
        bootstrap_summary_records
    )

    # ========================================================
    # ROBUST HETEROGENEITY
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "CALCULATING SUPPORTED SUBGROUP HETEROGENEITY"
    )

    print("=" * 60)

    supported_heterogeneity = (
        calculate_supported_heterogeneity(
            confidence_interval_results
        )
    )

    # ========================================================
    # RELIABILITY SUMMARY
    # ========================================================

    reliability_summary = (
        bootstrap_summary[
            [
                "Subgroup_Type",
                "Subgroup",
                "Sample_Size",
                "Positive_Count",
                "Negative_Count",
                "Meets_Minimum_Sample_Size",
                "Meets_Minimum_Positive_Events",
                "Meets_Minimum_Negative_Events",
                "Adequately_Supported",
                "Reliability_Status",
                "Interpretation_Status"
            ]
        ]
        .copy()
    )

    # ========================================================
    # METADATA
    # ========================================================

    metadata = pd.DataFrame([
        {
            "Framework":
            "CogniGuard-ML",

            "Analysis":
            "Subgroup Reliability and Bootstrap Uncertainty Audit",

            "Evaluation_Cohort":
            "BRFSS 2024 Temporal Validation",

            "Prediction_Source":
            "Existing Locked Temporal Predictions",

            "Bootstrap_Strategy":
            "Within-Subgroup Stratified Bootstrap",

            "Bootstrap_Repetitions":
            BOOTSTRAP_REPETITIONS,

            "Confidence_Level":
            CONFIDENCE_LEVEL,

            "Confidence_Interval_Method":
            "Percentile Bootstrap",

            "Minimum_Subgroup_Size":
            MINIMUM_SUBGROUP_SIZE,

            "Minimum_Positive_Events":
            MINIMUM_POSITIVE_EVENTS,

            "Minimum_Negative_Events":
            MINIMUM_NEGATIVE_EVENTS,

            "Sparse_Subgroups_Excluded_From_Reporting":
            False,

            "Sparse_Subgroups_Excluded_From_Supported_Heterogeneity":
            True,

            "Model_Retrained":
            False,

            "Preprocessing_Refitted":
            False,

            "Threshold_Modified":
            False,

            "Subgroup_Specific_Optimization":
            False
        }
    ])

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    confidence_interval_results.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_bootstrap_confidence_intervals.csv"
        ),
        index=False
    )

    bootstrap_summary.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_bootstrap_summary.csv"
        ),
        index=False
    )

    reliability_summary.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_reliability_summary.csv"
        ),
        index=False
    )

    supported_heterogeneity.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "supported_subgroup_heterogeneity.csv"
        ),
        index=False
    )

    metadata.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_uncertainty_metadata.csv"
        ),
        index=False
    )

    # ========================================================
    # DISPLAY RELIABILITY SUMMARY
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "SUBGROUP RELIABILITY SUMMARY"
    )

    print("=" * 60)

    print(
        reliability_summary.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY KEY CONFIDENCE INTERVALS
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "KEY SUBGROUP 95% BOOTSTRAP CONFIDENCE INTERVALS"
    )

    print("=" * 60)

    key_metrics = [
        "Balanced_Accuracy",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "MCC"
    ]

    key_confidence_intervals = (
        confidence_interval_results[
            confidence_interval_results[
                "Metric"
            ].isin(
                key_metrics
            )
        ][
            [
                "Subgroup_Type",
                "Subgroup",
                "Sample_Size",
                "Reliability_Status",
                "Metric",
                "Point_Estimate",
                "CI_Lower",
                "CI_Upper",
                "CI_Width"
            ]
        ]
        .copy()
    )

    print(
        key_confidence_intervals.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY SUPPORTED HETEROGENEITY
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "ADEQUATELY SUPPORTED SUBGROUP HETEROGENEITY"
    )

    print("=" * 60)

    if len(
        supported_heterogeneity
    ) > 0:

        important_heterogeneity_metrics = [
            "Balanced_Accuracy",
            "Recall",
            "Specificity",
            "F1",
            "ROC_AUC",
            "MCC"
        ]

        heterogeneity_display = (
            supported_heterogeneity[
                supported_heterogeneity[
                    "Metric"
                ].isin(
                    important_heterogeneity_metrics
                )
            ]
            .copy()
        )

        print(
            heterogeneity_display.to_string(
                index=False
            )
        )

    else:

        print(
            "No subgroup dimension contained at least "
            "two adequately supported groups."
        )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "SUBGROUP UNCERTAINTY AUDIT COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        "\nSaved Files"
    )

    print(
        "1. results/subgroup/"
        "subgroup_bootstrap_confidence_intervals.csv"
    )

    print(
        "2. results/subgroup/"
        "subgroup_bootstrap_summary.csv"
    )

    print(
        "3. results/subgroup/"
        "subgroup_reliability_summary.csv"
    )

    print(
        "4. results/subgroup/"
        "supported_subgroup_heterogeneity.csv"
    )

    print(
        "5. results/subgroup/"
        "subgroup_uncertainty_metadata.csv"
    )

    print(
        "\nSparse subgroups were retained in reporting."
    )

    print(
        "Sparse subgroups were marked descriptive only."
    )

    print(
        "Supported heterogeneity analysis used only "
        "adequately supported subgroups."
    )

    print(
        "The locked model was NOT retrained."
    )

    print(
        "The locked threshold was NOT modified."
    )

    print(
        "No subgroup-specific optimization was performed."
    )


if __name__ == "__main__":

    main()