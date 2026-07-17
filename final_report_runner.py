"""
============================================================
CogniGuard-ML
Final Automated Research Report Generator
============================================================

Purpose
-------
Consolidate the locked CogniGuard-ML experimental results into
publication-oriented machine-readable summary tables.

The report combines:
- Temporal CV baseline benchmarking
- AutoML model selection
- Hyperparameter optimization
- Locked threshold selection
- Temporal validation
- Development calibration analysis
- TreeSHAP explainability
- Subgroup reliability and uncertainty analysis

Important
---------
This script performs reporting only.

- No model is trained.
- No model is optimized.
- No preprocessing is fitted.
- No threshold is selected or modified.
- BRFSS 2024 predictions are not regenerated.
============================================================
"""

import os

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

REPORT_DIRECTORY = "results/final_report"


PATHS = {
    "cv_baseline":
        "results/reports/temporal_cv_baseline_results.csv",

    "automl_ranking":
        "results/reports/automl_cv_model_ranking.csv",

    "selected_model":
        "results/reports/selected_model.csv",

    "best_parameters":
        "results/reports/best_lightgbm_parameters.csv",

    "threshold":
        "results/reports/selected_threshold.csv",

    "temporal_validation":
        "results/reports/temporal_validation_results.csv",

    "development_temporal_comparison":
        "results/reports/development_vs_temporal_comparison.csv",

    "calibration":
        "results/reports/development_calibration_comparison.csv",

    "grouped_shap":
        (
            "results/explainability/"
            "grouped_original_feature_shap_importance.csv"
        ),

    "subgroup_reliability":
        (
            "results/subgroup/"
            "subgroup_reliability_summary.csv"
        ),

    "subgroup_ci":
        (
            "results/subgroup/"
            "subgroup_bootstrap_confidence_intervals.csv"
        ),

    "supported_heterogeneity":
        (
            "results/subgroup/"
            "supported_subgroup_heterogeneity.csv"
        )
}


# ============================================================
# FILE LOADING
# ============================================================

def load_required_csv(
    label,
    path
):

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Required result file is missing.\n"
            f"Label : {label}\n"
            f"Path  : {path}"
        )

    dataframe = pd.read_csv(path)

    print(
        f"{label:<35}: "
        f"{dataframe.shape}"
    )

    return dataframe


# ============================================================
# HELPER: FIND COLUMN
# ============================================================

def find_column(
    dataframe,
    candidates,
    label
):

    normalized_columns = {
        str(column).strip().lower():
        column
        for column in dataframe.columns
    }

    for candidate in candidates:

        normalized_candidate = (
            str(candidate)
            .strip()
            .lower()
        )

        if normalized_candidate in normalized_columns:

            return normalized_columns[
                normalized_candidate
            ]

    raise RuntimeError(
        f"Could not identify {label} column.\n"
        f"Available columns: "
        f"{dataframe.columns.tolist()}"
    )


# ============================================================
# HELPER: EXTRACT SINGLE VALUE
# ============================================================

def extract_single_value(
    dataframe,
    candidates,
    label
):

    column = find_column(
        dataframe=dataframe,
        candidates=candidates,
        label=label
    )

    if len(dataframe) == 0:

        raise RuntimeError(
            f"{label} table is empty."
        )

    return dataframe.iloc[0][column]


# ============================================================
# BASELINE TABLE
# ============================================================

def create_baseline_table(
    cv_baseline
):

    preferred_columns = [
        "Model",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "MCC",
        "Brier_Score"
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in cv_baseline.columns
    ]

    baseline_table = (
        cv_baseline[
            available_columns
        ]
        .copy()
    )

    if "F1" in baseline_table.columns:

        baseline_table = (
            baseline_table
            .sort_values(
                by=[
                    "F1",
                    "MCC",
                    "ROC_AUC"
                ],
                ascending=[
                    False,
                    False,
                    False
                ]
            )
            .reset_index(
                drop=True
            )
        )

    baseline_table.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(baseline_table) + 1
        )
    )

    return baseline_table


# ============================================================
# TEMPORAL PERFORMANCE TABLE
# ============================================================

def create_temporal_performance_table(
    temporal_validation
):

    metric_candidates = [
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

    if len(temporal_validation) == 0:

        raise RuntimeError(
            "Temporal validation result table is empty."
        )

    temporal_row = temporal_validation.iloc[0]

    records = []

    for metric in metric_candidates:

        if metric in temporal_validation.columns:

            records.append({
                "Metric":
                metric,

                "BRFSS_2024_Temporal_Performance":
                temporal_row[metric]
            })

    return pd.DataFrame(
        records
    )


# ============================================================
# CALIBRATION TABLE
# ============================================================

def create_calibration_table(
    calibration
):

    preferred_columns = [
        "Probability_Type",
        "Brier_Score",
        "Log_Loss",
        "ROC_AUC",
        "ECE",
        "Calibration_Intercept",
        "Calibration_Slope"
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in calibration.columns
    ]

    return (
        calibration[
            available_columns
        ]
        .copy()
    )


# ============================================================
# TOP SHAP TABLE
# ============================================================

def create_top_shap_table(
    grouped_shap,
    top_n=15
):

    rank_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Rank"
        ],
        label="SHAP rank"
    )

    feature_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Original_Feature"
        ],
        label="original SHAP feature"
    )

    importance_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Mean_Grouped_Absolute_SHAP"
        ],
        label="grouped absolute SHAP"
    )

    relative_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Relative_SHAP_Importance"
        ],
        label="relative SHAP importance"
    )

    cumulative_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Cumulative_Relative_SHAP_Importance"
        ],
        label="cumulative SHAP importance"
    )

    component_column = find_column(
        dataframe=grouped_shap,
        candidates=[
            "Encoded_Component_Count"
        ],
        label="encoded component count"
    )

    top_shap = (
        grouped_shap[
            [
                rank_column,
                feature_column,
                component_column,
                importance_column,
                relative_column,
                cumulative_column
            ]
        ]
        .sort_values(
            by=rank_column
        )
        .head(top_n)
        .copy()
    )

    return top_shap


# ============================================================
# SUBGROUP RELIABILITY SUMMARY
# ============================================================

def create_subgroup_reliability_table(
    subgroup_reliability
):

    preferred_columns = [
        "Subgroup_Type",
        "Subgroup",
        "Sample_Size",
        "Positive_Count",
        "Negative_Count",
        "Adequately_Supported",
        "Reliability_Status",
        "Interpretation_Status"
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in subgroup_reliability.columns
    ]

    return (
        subgroup_reliability[
            available_columns
        ]
        .copy()
    )


# ============================================================
# KEY SUBGROUP UNCERTAINTY TABLE
# ============================================================

def create_key_subgroup_ci_table(
    subgroup_ci
):

    key_metrics = [
        "Balanced_Accuracy",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "MCC"
    ]

    required_columns = [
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

    available_columns = [
        column
        for column in required_columns
        if column in subgroup_ci.columns
    ]

    key_table = (
        subgroup_ci[
            subgroup_ci["Metric"].isin(
                key_metrics
            )
        ][
            available_columns
        ]
        .copy()
    )

    return key_table


# ============================================================
# FRAMEWORK SUMMARY
# ============================================================

def create_framework_summary(
    selected_model,
    threshold,
    temporal_validation,
    calibration,
    grouped_shap,
    subgroup_reliability
):

    selected_model_name = extract_single_value(
        dataframe=selected_model,
        candidates=[
            "Model"
        ],
        label="selected model"
    )

    threshold_value = extract_single_value(
        dataframe=threshold,
        candidates=[
            "Threshold",
            "threshold"
        ],
        label="selected threshold"
    )

    temporal_row = temporal_validation.iloc[0]

    top_feature = (
        grouped_shap
        .sort_values(
            by="Rank"
        )
        .iloc[0][
            "Original_Feature"
        ]
    )

    supported_count = int(
        subgroup_reliability[
            "Adequately_Supported"
        ]
        .astype(bool)
        .sum()
    )

    sparse_count = int(
        (
            ~subgroup_reliability[
                "Adequately_Supported"
            ]
            .astype(bool)
        )
        .sum()
    )

    raw_calibration = calibration[
        calibration[
            "Probability_Type"
        ]
        ==
        "Raw OOF"
    ]

    calibrated = calibration[
        calibration[
            "Probability_Type"
        ]
        ==
        "Cross-Fitted Sigmoid Calibrated"
    ]

    raw_brier = (
        raw_calibration.iloc[0][
            "Brier_Score"
        ]
        if len(raw_calibration) > 0
        else np.nan
    )

    calibrated_brier = (
        calibrated.iloc[0][
            "Brier_Score"
        ]
        if len(calibrated) > 0
        else np.nan
    )

    raw_ece = (
        raw_calibration.iloc[0][
            "ECE"
        ]
        if len(raw_calibration) > 0
        else np.nan
    )

    calibrated_ece = (
        calibrated.iloc[0][
            "ECE"
        ]
        if len(calibrated) > 0
        else np.nan
    )

    summary_records = [
        {
            "Component":
            "Development Cohort",

            "Result":
            "BRFSS 2023"
        },
        {
            "Component":
            "Temporal Validation Cohort",

            "Result":
            "BRFSS 2024"
        },
        {
            "Component":
            "Selected Model",

            "Result":
            selected_model_name
        },
        {
            "Component":
            "Locked Classification Threshold",

            "Result":
            threshold_value
        },
        {
            "Component":
            "Temporal ROC-AUC",

            "Result":
            temporal_row.get(
                "ROC_AUC",
                np.nan
            )
        },
        {
            "Component":
            "Temporal Recall",

            "Result":
            temporal_row.get(
                "Recall",
                np.nan
            )
        },
        {
            "Component":
            "Temporal Specificity",

            "Result":
            temporal_row.get(
                "Specificity",
                np.nan
            )
        },
        {
            "Component":
            "Temporal F1",

            "Result":
            temporal_row.get(
                "F1",
                np.nan
            )
        },
        {
            "Component":
            "Temporal MCC",

            "Result":
            temporal_row.get(
                "MCC",
                np.nan
            )
        },
        {
            "Component":
            "Raw Development Brier Score",

            "Result":
            raw_brier
        },
        {
            "Component":
            "Calibrated Development Brier Score",

            "Result":
            calibrated_brier
        },
        {
            "Component":
            "Raw Development ECE",

            "Result":
            raw_ece
        },
        {
            "Component":
            "Calibrated Development ECE",

            "Result":
            calibrated_ece
        },
        {
            "Component":
            "Top Grouped TreeSHAP Predictor",

            "Result":
            top_feature
        },
        {
            "Component":
            "Adequately Supported Subgroups",

            "Result":
            supported_count
        },
        {
            "Component":
            "Sparse Descriptive Subgroups",

            "Result":
            sparse_count
        },
        {
            "Component":
            "Temporal Leakage Control",

            "Result":
            (
                "2024 isolated from training, preprocessing, "
                "model selection, optimization, threshold selection, "
                "calibration fitting, and SHAP ranking"
            )
        }
    ]

    return pd.DataFrame(
        summary_records
    )


# ============================================================
# AUDIT MANIFEST
# ============================================================

def create_audit_manifest():

    records = [
        {
            "Pipeline_Component":
            "Temporal cohort separation",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Fold-isolated preprocessing",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Cross-validated baseline benchmarking",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Automated model selection",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Hyperparameter optimization",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "OOF threshold selection",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Cross-fitted calibration analysis",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Grouped TreeSHAP ranking",

            "Development_Only":
            True,

            "BRFSS_2024_Accessed":
            False,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Locked one-shot temporal validation",

            "Development_Only":
            False,

            "BRFSS_2024_Accessed":
            True,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Locked temporal subgroup audit",

            "Development_Only":
            False,

            "BRFSS_2024_Accessed":
            True,

            "Status":
            "Completed"
        },
        {
            "Pipeline_Component":
            "Subgroup bootstrap uncertainty analysis",

            "Development_Only":
            False,

            "BRFSS_2024_Accessed":
            True,

            "Status":
            "Completed"
        }
    ]

    return pd.DataFrame(
        records
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "COGNIGUARD-ML FINAL AUTOMATED RESEARCH REPORT"
    )

    print("=" * 60)

    os.makedirs(
        REPORT_DIRECTORY,
        exist_ok=True
    )

    # ========================================================
    # LOAD ALL RESULTS
    # ========================================================

    print(
        "\nLoading Completed Experimental Results..."
    )

    loaded = {}

    for label, path in PATHS.items():

        loaded[label] = load_required_csv(
            label=label,
            path=path
        )

    # ========================================================
    # CREATE REPORT TABLES
    # ========================================================

    print(
        "\nCreating Publication-Oriented Summary Tables..."
    )

    baseline_table = create_baseline_table(
        loaded["cv_baseline"]
    )

    temporal_performance_table = (
        create_temporal_performance_table(
            loaded["temporal_validation"]
        )
    )

    calibration_table = create_calibration_table(
        loaded["calibration"]
    )

    top_shap_table = create_top_shap_table(
        loaded["grouped_shap"],
        top_n=15
    )

    subgroup_reliability_table = (
        create_subgroup_reliability_table(
            loaded["subgroup_reliability"]
        )
    )

    key_subgroup_ci_table = (
        create_key_subgroup_ci_table(
            loaded["subgroup_ci"]
        )
    )

    framework_summary = create_framework_summary(
        selected_model=loaded["selected_model"],
        threshold=loaded["threshold"],
        temporal_validation=loaded["temporal_validation"],
        calibration=loaded["calibration"],
        grouped_shap=loaded["grouped_shap"],
        subgroup_reliability=loaded[
            "subgroup_reliability"
        ]
    )

    audit_manifest = create_audit_manifest()

    # ========================================================
    # SAVE FINAL TABLES
    # ========================================================

    baseline_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_1_temporal_cv_model_comparison.csv"
        ),
        index=False
    )

    temporal_performance_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_2_locked_temporal_performance.csv"
        ),
        index=False
    )

    calibration_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_3_development_calibration.csv"
        ),
        index=False
    )

    top_shap_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_4_top_grouped_treeshap_predictors.csv"
        ),
        index=False
    )

    subgroup_reliability_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_5_subgroup_reliability.csv"
        ),
        index=False
    )

    key_subgroup_ci_table.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_6_subgroup_bootstrap_ci.csv"
        ),
        index=False
    )

    loaded[
        "supported_heterogeneity"
    ].to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "table_7_supported_subgroup_heterogeneity.csv"
        ),
        index=False
    )

    framework_summary.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "cogniguard_framework_summary.csv"
        ),
        index=False
    )

    audit_manifest.to_csv(
        os.path.join(
            REPORT_DIRECTORY,
            "leakage_resistance_audit_manifest.csv"
        ),
        index=False
    )

    # ========================================================
    # DISPLAY FRAMEWORK SUMMARY
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "COGNIGUARD-ML FRAMEWORK SUMMARY"
    )

    print("=" * 60)

    print(
        framework_summary.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY MODEL COMPARISON
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "FINAL TEMPORAL CV MODEL COMPARISON"
    )

    print("=" * 60)

    print(
        baseline_table.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY TEMPORAL PERFORMANCE
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "LOCKED BRFSS 2024 TEMPORAL PERFORMANCE"
    )

    print("=" * 60)

    print(
        temporal_performance_table.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY TOP SHAP PREDICTORS
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "TOP GROUPED TREESHAP PREDICTORS"
    )

    print("=" * 60)

    print(
        top_shap_table.to_string(
            index=False
        )
    )

    # ========================================================
    # DISPLAY LEAKAGE AUDIT
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "LEAKAGE-RESISTANCE AUDIT MANIFEST"
    )

    print("=" * 60)

    print(
        audit_manifest.to_string(
            index=False
        )
    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "FINAL AUTOMATED RESEARCH REPORT COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        "\nSaved Files"
    )

    print(
        "1. results/final_report/"
        "table_1_temporal_cv_model_comparison.csv"
    )

    print(
        "2. results/final_report/"
        "table_2_locked_temporal_performance.csv"
    )

    print(
        "3. results/final_report/"
        "table_3_development_calibration.csv"
    )

    print(
        "4. results/final_report/"
        "table_4_top_grouped_treeshap_predictors.csv"
    )

    print(
        "5. results/final_report/"
        "table_5_subgroup_reliability.csv"
    )

    print(
        "6. results/final_report/"
        "table_6_subgroup_bootstrap_ci.csv"
    )

    print(
        "7. results/final_report/"
        "table_7_supported_subgroup_heterogeneity.csv"
    )

    print(
        "8. results/final_report/"
        "cogniguard_framework_summary.csv"
    )

    print(
        "9. results/final_report/"
        "leakage_resistance_audit_manifest.csv"
    )

    print(
        "\nReporting only."
    )

    print(
        "No model was retrained."
    )

    print(
        "No preprocessing component was refitted."
    )

    print(
        "No threshold was selected or modified."
    )

    print(
        "BRFSS 2024 predictions were NOT regenerated."
    )


if __name__ == "__main__":

    main()