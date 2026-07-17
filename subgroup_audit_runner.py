"""
============================================================
CogniGuard-ML
Locked Temporal Subgroup Robustness Audit
============================================================

Purpose
-------
Evaluate the locked CogniGuard-ML model and locked development
threshold across clinically and demographically relevant
subgroups in the untouched BRFSS 2024 temporal validation cohort.

Important
---------
- Model parameters are NOT modified.
- Preprocessing is NOT refitted.
- Threshold is NOT modified.
- No subgroup-specific threshold optimization is performed.
- BRFSS 2024 is used only for locked temporal evaluation.
============================================================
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


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "CIMEMLO1"
YEAR_COLUMN = "YEAR"

TEMPORAL_YEAR = 2024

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


PIPELINE_PATH = (
    "results/models/"
    "temporal_optimized_lightgbm_pipeline.pkl"
)

THRESHOLD_PATH = (
    "results/models/"
    "locked_threshold.pkl"
)

MERGED_DATA_PATH = (
    "results/merged_dataset.csv"
)

OUTPUT_DIRECTORY = (
    "results/subgroup"
)


# ============================================================
# AGE GROUP DEFINITIONS
# ============================================================

AGE_GROUP_ORDER = [
    "18-44",
    "45-54",
    "55-64",
    "65-74",
    "75+"
]


# ============================================================
# SEX LABELS
# ============================================================

SEX_LABELS = {
    1: "Male",
    2: "Female"
}


# ============================================================
# BRFSS _RACE LABELS
# ============================================================

RACE_LABELS = {
    1: "White only, non-Hispanic",
    2: "Black only, non-Hispanic",
    3: "American Indian or Alaska Native only",
    4: "Asian only, non-Hispanic",
    5: "Native Hawaiian or Pacific Islander only",
    6: "Other race only, non-Hispanic",
    7: "Multiracial, non-Hispanic",
    8: "Hispanic",
    9: "Unknown or refused"
}


# ============================================================
# HELPER: NORMALIZE NUMERIC SERIES
# ============================================================

def normalize_numeric_series(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


# ============================================================
# HELPER: CREATE AGE GROUPS
# ============================================================

def create_age_groups(age_series):

    age_numeric = normalize_numeric_series(
        age_series
    )

    age_group = pd.cut(
        age_numeric,
        bins=[
            -np.inf,
            44,
            54,
            64,
            74,
            np.inf
        ],
        labels=AGE_GROUP_ORDER,
        ordered=True
    )

    return age_group


# ============================================================
# HELPER: CREATE SEX GROUPS
# ============================================================

def create_sex_groups(sex_series):

    sex_numeric = normalize_numeric_series(
        sex_series
    )

    sex_group = sex_numeric.map(
        SEX_LABELS
    )

    sex_group = sex_group.fillna(
        "Unknown or Other"
    )

    return sex_group


# ============================================================
# HELPER: CREATE RACE GROUPS
# ============================================================

def create_race_groups(race_series):

    race_numeric = normalize_numeric_series(
        race_series
    )

    race_group = race_numeric.map(
        RACE_LABELS
    )

    race_group = race_group.fillna(
        "Unknown or Other"
    )

    return race_group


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

    total = len(
        y_true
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

    predicted_positive_count = int(
        np.sum(
            predictions == 1
        )
    )

    predicted_negative_count = int(
        np.sum(
            predictions == 0
        )
    )

    prevalence = (
        positive_count / total
        if total > 0
        else np.nan
    )

    predicted_positive_rate = (
        predicted_positive_count / total
        if total > 0
        else np.nan
    )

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

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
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
        "Sample_Size":
        total,

        "Positive_Count":
        positive_count,

        "Negative_Count":
        negative_count,

        "Observed_Positive_Prevalence":
        prevalence,

        "Predicted_Positive_Count":
        predicted_positive_count,

        "Predicted_Negative_Count":
        predicted_negative_count,

        "Predicted_Positive_Rate":
        predicted_positive_rate,

        "Accuracy":
        accuracy_score(
            y_true,
            predictions
        ),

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
        ),

        "Cohen_Kappa":
        cohen_kappa_score(
            y_true,
            predictions
        ),

        "Brier_Score":
        brier_score_loss(
            y_true,
            probabilities
        ),

        "False_Positive_Rate":
        false_positive_rate,

        "False_Negative_Rate":
        false_negative_rate,

        "TN":
        int(tn),

        "FP":
        int(fp),

        "FN":
        int(fn),

        "TP":
        int(tp)
    }


# ============================================================
# SUBGROUP EVALUATION
# ============================================================

def evaluate_subgroups(
    audit_dataframe,
    group_column,
    group_type
):

    subgroup_records = []

    group_values = (
        audit_dataframe[
            group_column
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if group_type == "Age":

        group_values = [
            group
            for group in AGE_GROUP_ORDER
            if group in group_values
        ]

    else:

        group_values = sorted(
            group_values,
            key=str
        )

    for group_value in group_values:

        subgroup = audit_dataframe[
            audit_dataframe[group_column]
            ==
            group_value
        ].copy()

        if len(subgroup) == 0:

            continue

        metrics = calculate_metrics(
            y_true=subgroup["True_Target"],
            probabilities=subgroup["Probability"],
            predictions=subgroup["Prediction"]
        )

        subgroup_records.append({
            "Subgroup_Type":
            group_type,

            "Subgroup":
            str(group_value),

            **metrics
        })

    return subgroup_records


# ============================================================
# PERFORMANCE RANGE AUDIT
# ============================================================

def calculate_performance_ranges(
    subgroup_results
):

    audit_metrics = [
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "ROC_AUC",
        "MCC",
        "Brier_Score",
        "False_Positive_Rate",
        "False_Negative_Rate"
    ]

    range_records = []

    for subgroup_type in subgroup_results[
        "Subgroup_Type"
    ].unique():

        subgroup_data = subgroup_results[
            subgroup_results["Subgroup_Type"]
            ==
            subgroup_type
        ]

        for metric in audit_metrics:

            valid_data = subgroup_data[
                [
                    "Subgroup",
                    metric
                ]
            ].dropna()

            if len(valid_data) == 0:

                continue

            minimum_index = valid_data[
                metric
            ].idxmin()

            maximum_index = valid_data[
                metric
            ].idxmax()

            minimum_value = subgroup_data.loc[
                minimum_index,
                metric
            ]

            maximum_value = subgroup_data.loc[
                maximum_index,
                metric
            ]

            minimum_group = subgroup_data.loc[
                minimum_index,
                "Subgroup"
            ]

            maximum_group = subgroup_data.loc[
                maximum_index,
                "Subgroup"
            ]

            absolute_range = (
                maximum_value
                -
                minimum_value
            )

            range_records.append({
                "Subgroup_Type":
                subgroup_type,

                "Metric":
                metric,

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
            })

    return pd.DataFrame(
        range_records
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "COGNIGUARD-ML LOCKED TEMPORAL SUBGROUP AUDIT"
    )

    print("=" * 60)

    os.makedirs(
        OUTPUT_DIRECTORY,
        exist_ok=True
    )

    # ========================================================
    # LOAD LOCKED PIPELINE
    # ========================================================

    print(
        "\nLoading Locked Optimized Pipeline..."
    )

    pipeline = joblib.load(
        PIPELINE_PATH
    )

    print(
        "Locked optimized pipeline loaded."
    )

    # ========================================================
    # LOAD LOCKED THRESHOLD
    # ========================================================

    print(
        "\nLoading Locked Development Threshold..."
    )

    threshold_object = joblib.load(
        THRESHOLD_PATH
    )

    if isinstance(
        threshold_object,
        dict
    ):

        if "threshold" in threshold_object:

            locked_threshold = float(
                threshold_object["threshold"]
            )

        elif "Threshold" in threshold_object:

            locked_threshold = float(
                threshold_object["Threshold"]
            )

        else:

            raise RuntimeError(
                "Threshold dictionary does not contain "
                "a recognized threshold key."
            )

    else:

        locked_threshold = float(
            threshold_object
        )

    print(
        "Locked Threshold :",
        f"{locked_threshold:.3f}"
    )

    print(
        "Threshold Source : BRFSS 2023 5-Fold OOF"
    )

    # ========================================================
    # LOAD BRFSS 2024 TEMPORAL COHORT
    # ========================================================

    print(
        "\nLoading BRFSS 2024 Temporal Validation Cohort..."
    )

    required_columns = list(
        dict.fromkeys(
            [
                *FEATURES,
                TARGET,
                YEAR_COLUMN
            ]
        )
    )

    dataframe = pd.read_csv(
        MERGED_DATA_PATH,
        usecols=required_columns
    )

    temporal = dataframe[
        (
            dataframe[YEAR_COLUMN]
            ==
            TEMPORAL_YEAR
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

    temporal = temporal.reset_index(
        drop=True
    )

    X_temporal = temporal[
        FEATURES
    ].copy()

    y_temporal = temporal[
        TARGET
    ].astype(
        int
    ).copy()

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

    # ========================================================
    # LOCKED ONE-SHOT PREDICTION
    # ========================================================

    print(
        "\nRunning Locked One-Shot Temporal Prediction..."
    )

    probabilities = pipeline.predict_proba(
        X_temporal
    )[:, 1]

    predictions = (
        probabilities
        >=
        locked_threshold
    ).astype(
        int
    )

    print(
        "Prediction completed successfully."
    )

    # ========================================================
    # BUILD AUDIT DATAFRAME
    # ========================================================

    print(
        "\nCreating Subgroup Audit Dataset..."
    )

    audit_dataframe = pd.DataFrame({
        "True_Target":
        y_temporal.to_numpy(),

        "Probability":
        probabilities,

        "Prediction":
        predictions,

        "Age_Group":
        create_age_groups(
            temporal["_AGE80"]
        ),

        "Sex_Group":
        create_sex_groups(
            temporal["SEXVAR"]
        ),

        "Race_Group":
        create_race_groups(
            temporal["_RACE"]
        )
    })

    print(
        "Audit Dataset Shape :",
        audit_dataframe.shape
    )

    # ========================================================
    # OVERALL TEMPORAL PERFORMANCE
    # ========================================================

    print(
        "\nCalculating Overall Temporal Performance..."
    )

    overall_metrics = calculate_metrics(
        y_true=audit_dataframe["True_Target"],
        probabilities=audit_dataframe["Probability"],
        predictions=audit_dataframe["Prediction"]
    )

    overall_results = pd.DataFrame([
        {
            "Evaluation_Cohort":
            "BRFSS 2024 Temporal Validation",

            "Threshold":
            locked_threshold,

            **overall_metrics
        }
    ])

    # ========================================================
    # SUBGROUP PERFORMANCE
    # ========================================================

    print(
        "\nEvaluating Age Subgroups..."
    )

    subgroup_records = []

    subgroup_records.extend(
        evaluate_subgroups(
            audit_dataframe=audit_dataframe,
            group_column="Age_Group",
            group_type="Age"
        )
    )

    print(
        "Evaluating Sex Subgroups..."
    )

    subgroup_records.extend(
        evaluate_subgroups(
            audit_dataframe=audit_dataframe,
            group_column="Sex_Group",
            group_type="Sex"
        )
    )

    print(
        "Evaluating Race/Ethnicity Subgroups..."
    )

    subgroup_records.extend(
        evaluate_subgroups(
            audit_dataframe=audit_dataframe,
            group_column="Race_Group",
            group_type="Race/Ethnicity"
        )
    )

    subgroup_results = pd.DataFrame(
        subgroup_records
    )

    # ========================================================
    # PERFORMANCE HETEROGENEITY
    # ========================================================

    print(
        "\nCalculating Subgroup Performance Ranges..."
    )

    performance_ranges = (
        calculate_performance_ranges(
            subgroup_results
        )
    )

    # ========================================================
    # METADATA
    # ========================================================

    metadata = pd.DataFrame([
        {
            "Framework":
            "CogniGuard-ML",

            "Evaluation_Type":
            "Locked Temporal Subgroup Robustness Audit",

            "Development_Cohort":
            "BRFSS 2023",

            "Temporal_Validation_Cohort":
            "BRFSS 2024",

            "Threshold":
            locked_threshold,

            "Threshold_Source":
            "BRFSS 2023 5-Fold OOF",

            "Subgroup_Dimensions":
            "Age; Sex; Race/Ethnicity",

            "Subgroup_Specific_Thresholds":
            False,

            "Model_Retrained":
            False,

            "Preprocessing_Refitted":
            False,

            "Threshold_Modified":
            False,

            "Temporal_Data_Used_For_Optimization":
            False
        }
    ])

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    audit_dataframe.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "brfss_2024_subgroup_predictions.csv"
        ),
        index=False
    )

    overall_results.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "overall_temporal_performance.csv"
        ),
        index=False
    )

    subgroup_results.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_performance_results.csv"
        ),
        index=False
    )

    performance_ranges.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_performance_ranges.csv"
        ),
        index=False
    )

    metadata.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "subgroup_audit_metadata.csv"
        ),
        index=False
    )

    # ========================================================
    # DISPLAY OVERALL PERFORMANCE
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "OVERALL BRFSS 2024 LOCKED PERFORMANCE"
    )

    print("=" * 60)

    display_metrics = [
        "Sample_Size",
        "Observed_Positive_Prevalence",
        "Predicted_Positive_Rate",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "ROC_AUC",
        "MCC",
        "Brier_Score"
    ]

    for metric in display_metrics:

        value = overall_metrics[
            metric
        ]

        if metric == "Sample_Size":

            print(
                f"{metric:<30}: {int(value)}"
            )

        else:

            print(
                f"{metric:<30}: {value:.4f}"
            )

    # ========================================================
    # DISPLAY SUBGROUP RESULTS
    # ========================================================

    display_columns = [
        "Subgroup",
        "Sample_Size",
        "Observed_Positive_Prevalence",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "ROC_AUC",
        "MCC"
    ]

    for subgroup_type in [
        "Age",
        "Sex",
        "Race/Ethnicity"
    ]:

        print("\n" + "=" * 60)

        print(
            f"{subgroup_type.upper()} SUBGROUP PERFORMANCE"
        )

        print("=" * 60)

        subgroup_display = subgroup_results[
            subgroup_results["Subgroup_Type"]
            ==
            subgroup_type
        ][
            display_columns
        ]

        print(
            subgroup_display.to_string(
                index=False
            )
        )

    # ========================================================
    # DISPLAY HETEROGENEITY RANGES
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "SUBGROUP PERFORMANCE HETEROGENEITY"
    )

    print("=" * 60)

    important_range_metrics = [
        "Balanced_Accuracy",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "MCC"
    ]

    range_display = performance_ranges[
        performance_ranges["Metric"].isin(
            important_range_metrics
        )
    ][
        [
            "Subgroup_Type",
            "Metric",
            "Minimum_Group",
            "Minimum_Value",
            "Maximum_Group",
            "Maximum_Value",
            "Absolute_Range"
        ]
    ]

    print(
        range_display.to_string(
            index=False
        )
    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "TEMPORAL SUBGROUP AUDIT COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        "\nSaved Files"
    )

    print(
        "1. results/subgroup/"
        "brfss_2024_subgroup_predictions.csv"
    )

    print(
        "2. results/subgroup/"
        "overall_temporal_performance.csv"
    )

    print(
        "3. results/subgroup/"
        "subgroup_performance_results.csv"
    )

    print(
        "4. results/subgroup/"
        "subgroup_performance_ranges.csv"
    )

    print(
        "5. results/subgroup/"
        "subgroup_audit_metadata.csv"
    )

    print(
        "\nThe locked model was NOT modified."
    )

    print(
        "The locked threshold was NOT modified."
    )

    print(
        "No subgroup-specific optimization was performed."
    )

    print(
        "BRFSS 2024 was used only for locked "
        "temporal subgroup evaluation."
    )


if __name__ == "__main__":

    main()