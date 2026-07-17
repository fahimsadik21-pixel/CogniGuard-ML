"""
============================================================
CogniGuard-ML

Publication Figure Generator
============================================================

Generates:

Figure 1  - CogniGuard-ML framework workflow
Figure 2  - Temporal CV model comparison
Figure 3  - Threshold optimization profile
Figure 4  - Development and temporal ROC curves
Figure 5  - Development calibration reliability diagram
Figure 6  - Grouped TreeSHAP predictor importance
Figure 7  - Development versus temporal performance
Figure 8  - Subgroup ROC-AUC with bootstrap confidence intervals

All figures are saved as:
- PNG, 300 DPI
- PDF, vector format

This script performs reporting only.

No model is trained.
No preprocessing is fitted.
No threshold is modified.
============================================================
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import auc
from sklearn.metrics import roc_curve


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIRECTORY = Path(
    "results/figures"
)

CV_RESULTS_PATH = Path(
    "results/reports/"
    "temporal_cv_baseline_results.csv"
)

THRESHOLD_RESULTS_PATH = Path(
    "results/reports/"
    "threshold_search_results.csv"
)

CALIBRATION_BINS_PATH = Path(
    "results/reports/"
    "development_calibration_bins.csv"
)

OOF_PREDICTIONS_PATH = Path(
    "results/predictions/"
    "temporal_lightgbm_oof_predictions.csv"
)

TEMPORAL_PREDICTIONS_PATH = Path(
    "results/predictions/"
    "brfss_2024_temporal_predictions.csv"
)

GROUPED_SHAP_PATH = Path(
    "results/explainability/"
    "grouped_original_feature_shap_importance.csv"
)

DEVELOPMENT_TEMPORAL_COMPARISON_PATH = Path(
    "results/reports/"
    "development_vs_temporal_comparison.csv"
)

SUBGROUP_CI_PATH = Path(
    "results/subgroup/"
    "subgroup_bootstrap_confidence_intervals.csv"
)

SELECTED_THRESHOLD_PATH = Path(
    "results/reports/"
    "selected_threshold.csv"
)

FIGURE_DPI = 300

TOP_SHAP_FEATURES = 15


# ============================================================
# DISPLAY LABELS
# ============================================================

FEATURE_LABELS = {
    "MENTHLTH":
    "Mentally unhealthy days",

    "GENHLTH":
    "General health",

    "HAVARTH4":
    "Arthritis history",

    "PHYSHLTH":
    "Physically unhealthy days",

    "EMPLOY1":
    "Employment status",

    "_AGE80":
    "Age",

    "INCOME3":
    "Household income",

    "SMOKE100":
    "Lifetime smoking exposure",

    "ALCDAY4":
    "Alcohol-use measure",

    "_BMI5":
    "Body mass index",

    "CHCCOPD3":
    "COPD history",

    "MARITAL":
    "Marital status",

    "CVDSTRK3":
    "Stroke history",

    "SEXVAR":
    "Sex",

    "_RACE":
    "Race/ethnicity",

    "EDUCA":
    "Education",

    "_TOTINDA":
    "Physical activity",

    "DIABETE4":
    "Diabetes status",

    "CHCKDNY2":
    "Kidney disease",

    "CVDCRHD4":
    "Coronary heart disease"
}


MODEL_LABELS = {
    "Logistic Regression":
    "Logistic Regression",

    "Random Forest":
    "Random Forest",

    "XGBoost":
    "XGBoost",

    "LightGBM":
    "LightGBM",

    "CatBoost":
    "CatBoost"
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_csv(
    path: Path,
    description: str
) -> pd.DataFrame:

    if not path.exists():

        raise FileNotFoundError(
            f"{description} file not found:\n"
            f"{path}"
        )

    dataframe = pd.read_csv(
        path
    )

    if dataframe.empty:

        raise RuntimeError(
            f"{description} file is empty:\n"
            f"{path}"
        )

    return dataframe


def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    required: bool = True
):

    column_lookup = {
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

        if normalized_candidate in column_lookup:

            return column_lookup[
                normalized_candidate
            ]

    if required:

        raise RuntimeError(
            "Required column not found.\n"
            f"Candidates: {candidates}\n"
            f"Available: {dataframe.columns.tolist()}"
        )

    return None


def save_figure(
    figure,
    filename_stem: str
):

    png_path = (
        OUTPUT_DIRECTORY
        /
        f"{filename_stem}.png"
    )

    pdf_path = (
        OUTPUT_DIRECTORY
        /
        f"{filename_stem}.pdf"
    )

    figure.savefig(
        png_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    plt.close(
        figure
    )

    print(
        f"Saved: {png_path}"
    )

    print(
        f"Saved: {pdf_path}"
    )


def add_panel_label(
    axis,
    label
):

    axis.text(
        -0.08,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top"
    )


# ============================================================
# FIGURE 1
# FRAMEWORK WORKFLOW
# ============================================================

def create_framework_workflow():

    print(
        "\nGenerating Figure 1: Framework Workflow..."
    )

    stages = [
        (
            "Population Health Data",
            "BRFSS 2023 and BRFSS 2024"
        ),
        (
            "Temporal Cohort Isolation",
            "2023 development | 2024 validation"
        ),
        (
            "Fold-Isolated Preprocessing",
            "Imputation and encoding inside CV folds"
        ),
        (
            "Automated Model Benchmarking",
            "Five candidate classifiers"
        ),
        (
            "AutoML Model Selection",
            "F1 → MCC → ROC-AUC → Recall"
        ),
        (
            "Optuna Optimization",
            "Development-only stratified CV"
        ),
        (
            "OOF Threshold Selection",
            "Minimum recall constraint ≥ 0.80"
        ),
        (
            "Locked Temporal Validation",
            "Untuned evaluation on BRFSS 2024"
        ),
        (
            "Calibration and TreeSHAP",
            "Development-only reliability and explanation"
        ),
        (
            "Subgroup and Leakage Audits",
            "Robustness, uncertainty, reproducibility"
        )
    ]

    figure, axis = plt.subplots(
        figsize=(11, 13)
    )

    axis.set_xlim(
        0,
        10
    )

    axis.set_ylim(
        0,
        len(stages) + 1
    )

    axis.axis(
        "off"
    )

    box_x = 1.0

    box_width = 8.0

    box_height = 0.72

    for index, (
        title,
        subtitle
    ) in enumerate(stages):

        y_position = (
            len(stages)
            -
            index
        )

        rectangle = plt.Rectangle(
            (
                box_x,
                y_position - box_height / 2
            ),
            box_width,
            box_height,
            fill=False,
            linewidth=1.5
        )

        axis.add_patch(
            rectangle
        )

        axis.text(
            box_x + box_width / 2,
            y_position + 0.10,
            title,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold"
        )

        axis.text(
            box_x + box_width / 2,
            y_position - 0.17,
            subtitle,
            ha="center",
            va="center",
            fontsize=9
        )

        if index < len(stages) - 1:

            next_y = y_position - 1

            axis.annotate(
                "",
                xy=(
                    box_x + box_width / 2,
                    next_y + box_height / 2
                ),
                xytext=(
                    box_x + box_width / 2,
                    y_position - box_height / 2
                ),
                arrowprops={
                    "arrowstyle":
                    "->",

                    "linewidth":
                    1.3
                }
            )

    axis.set_title(
        "CogniGuard-ML Leakage-Resistant "
        "Explainable AutoML Framework",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    save_figure(
        figure,
        "figure_1_cogniguard_framework"
    )


# ============================================================
# FIGURE 2
# TEMPORAL CV MODEL COMPARISON
# ============================================================

def create_cv_model_comparison():

    print(
        "\nGenerating Figure 2: "
        "Temporal CV Model Comparison..."
    )

    dataframe = load_csv(
        CV_RESULTS_PATH,
        "Temporal CV results"
    )

    dataframe = dataframe.copy()

    dataframe["Model"] = dataframe[
        "Model"
    ].map(
        MODEL_LABELS
    ).fillna(
        dataframe["Model"]
    )

    dataframe = dataframe.sort_values(
        by="F1",
        ascending=True
    )

    metrics = [
        "F1",
        "MCC",
        "ROC_AUC",
        "Balanced_Accuracy"
    ]

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12, 9)
    )

    axes = axes.flatten()

    for panel_index, (
        axis,
        metric
    ) in enumerate(
        zip(
            axes,
            metrics
        )
    ):

        axis.barh(
            dataframe["Model"],
            dataframe[metric]
        )

        axis.set_xlabel(
            metric.replace(
                "_",
                " "
            )
        )

        axis.set_xlim(
            0,
            1
        )

        axis.grid(
            axis="x",
            alpha=0.3
        )

        for row_index, value in enumerate(
            dataframe[metric]
        ):

            axis.text(
                value + 0.01,
                row_index,
                f"{value:.3f}",
                va="center",
                fontsize=8
            )

        add_panel_label(
            axis,
            chr(
                65 + panel_index
            )
        )

    figure.suptitle(
        "Development-Only Temporal Cross-Validated "
        "Model Performance",
        fontsize=14,
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_2_temporal_cv_model_comparison"
    )


# ============================================================
# FIGURE 3
# THRESHOLD OPTIMIZATION
# ============================================================

def create_threshold_profile():

    print(
        "\nGenerating Figure 3: "
        "Threshold Optimization Profile..."
    )

    dataframe = load_csv(
        THRESHOLD_RESULTS_PATH,
        "Threshold search results"
    )

    threshold_column = find_column(
        dataframe,
        [
            "Threshold",
            "threshold"
        ]
    )

    f1_column = find_column(
        dataframe,
        [
            "F1"
        ]
    )

    recall_column = find_column(
        dataframe,
        [
            "Recall",
            "Sensitivity"
        ]
    )

    specificity_column = find_column(
        dataframe,
        [
            "Specificity"
        ]
    )

    mcc_column = find_column(
        dataframe,
        [
            "MCC"
        ]
    )

    selected_dataframe = load_csv(
        SELECTED_THRESHOLD_PATH,
        "Selected threshold"
    )

    selected_threshold_column = find_column(
        selected_dataframe,
        [
            "Threshold",
            "threshold"
        ]
    )

    selected_threshold = float(
        selected_dataframe.iloc[0][
            selected_threshold_column
        ]
    )

    dataframe = dataframe.sort_values(
        threshold_column
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        dataframe[threshold_column],
        dataframe[f1_column],
        label="F1"
    )

    axis.plot(
        dataframe[threshold_column],
        dataframe[recall_column],
        label="Recall"
    )

    axis.plot(
        dataframe[threshold_column],
        dataframe[specificity_column],
        label="Specificity"
    )

    axis.plot(
        dataframe[threshold_column],
        dataframe[mcc_column],
        label="MCC"
    )

    axis.axhline(
        0.80,
        linestyle="--",
        linewidth=1.2,
        label="Minimum recall constraint"
    )

    axis.axvline(
        selected_threshold,
        linestyle="--",
        linewidth=1.5,
        label=(
            "Locked threshold "
            f"({selected_threshold:.3f})"
        )
    )

    axis.set_xlabel(
        "Classification Threshold"
    )

    axis.set_ylabel(
        "Metric Value"
    )

    axis.set_ylim(
        0,
        1
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend(
        loc="best"
    )

    axis.set_title(
        "Development OOF Threshold Optimization",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_3_threshold_optimization"
    )


# ============================================================
# FIGURE 4
# DEVELOPMENT AND TEMPORAL ROC
# ============================================================

def create_roc_curves():

    print(
        "\nGenerating Figure 4: ROC Curves..."
    )

    oof = load_csv(
        OOF_PREDICTIONS_PATH,
        "Development OOF predictions"
    )

    temporal = load_csv(
        TEMPORAL_PREDICTIONS_PATH,
        "Temporal predictions"
    )

    development_target = find_column(
        oof,
        [
            "True_Target"
        ]
    )

    development_probability = find_column(
        oof,
        [
            "OOF_Probability"
        ]
    )

    temporal_target = find_column(
        temporal,
        [
            "True_Target"
        ]
    )

    temporal_probability = find_column(
        temporal,
        [
            "Predicted_Probability"
        ]
    )

    development_fpr, development_tpr, _ = roc_curve(
        oof[development_target],
        oof[development_probability]
    )

    temporal_fpr, temporal_tpr, _ = roc_curve(
        temporal[temporal_target],
        temporal[temporal_probability]
    )

    development_auc = auc(
        development_fpr,
        development_tpr
    )

    temporal_auc = auc(
        temporal_fpr,
        temporal_tpr
    )

    figure, axis = plt.subplots(
        figsize=(7.5, 7)
    )

    axis.plot(
        development_fpr,
        development_tpr,
        linewidth=2,
        label=(
            "BRFSS 2023 OOF "
            f"(AUC={development_auc:.3f})"
        )
    )

    axis.plot(
        temporal_fpr,
        temporal_tpr,
        linewidth=2,
        label=(
            "BRFSS 2024 temporal "
            f"(AUC={temporal_auc:.3f})"
        )
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Chance"
    )

    axis.set_xlabel(
        "False Positive Rate"
    )

    axis.set_ylabel(
        "True Positive Rate"
    )

    axis.set_xlim(
        0,
        1
    )

    axis.set_ylim(
        0,
        1
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend(
        loc="lower right"
    )

    axis.set_title(
        "Development and Temporal Discrimination",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_4_development_temporal_roc"
    )


# ============================================================
# FIGURE 5
# CALIBRATION RELIABILITY DIAGRAM
# ============================================================

def create_calibration_diagram():

    print(
        "\nGenerating Figure 5: "
        "Calibration Reliability Diagram..."
    )

    dataframe = load_csv(
        CALIBRATION_BINS_PATH,
        "Calibration bins"
    )

    probability_type_column = find_column(
        dataframe,
        [
            "Probability_Type"
        ]
    )

    predicted_column = find_column(
        dataframe,
        [
            "Mean_Predicted_Probability"
        ]
    )

    observed_column = find_column(
        dataframe,
        [
            "Observed_Positive_Rate"
        ]
    )

    figure, axis = plt.subplots(
        figsize=(7.5, 7)
    )

    probability_types = dataframe[
        probability_type_column
    ].dropna().unique()

    for probability_type in probability_types:

        subset = dataframe[
            dataframe[
                probability_type_column
            ]
            ==
            probability_type
        ].copy()

        subset = subset.dropna(
            subset=[
                predicted_column,
                observed_column
            ]
        )

        subset = subset.sort_values(
            predicted_column
        )

        axis.plot(
            subset[predicted_column],
            subset[observed_column],
            marker="o",
            linewidth=2,
            label=str(
                probability_type
            )
        )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.2,
        label="Perfect calibration"
    )

    axis.set_xlabel(
        "Mean Predicted Probability"
    )

    axis.set_ylabel(
        "Observed Positive Rate"
    )

    axis.set_xlim(
        0,
        1
    )

    axis.set_ylim(
        0,
        1
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend(
        loc="best"
    )

    axis.set_title(
        "Cross-Fitted Development Calibration",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_5_development_calibration"
    )


# ============================================================
# FIGURE 6
# GROUPED TREESHAP IMPORTANCE
# ============================================================

def create_shap_importance():

    print(
        "\nGenerating Figure 6: "
        "Grouped TreeSHAP Importance..."
    )

    dataframe = load_csv(
        GROUPED_SHAP_PATH,
        "Grouped TreeSHAP importance"
    )

    dataframe = (
        dataframe
        .sort_values(
            by="Rank"
        )
        .head(
            TOP_SHAP_FEATURES
        )
        .copy()
    )

    dataframe["Display_Label"] = dataframe[
        "Original_Feature"
    ].map(
        FEATURE_LABELS
    ).fillna(
        dataframe[
            "Original_Feature"
        ]
    )

    dataframe = dataframe.sort_values(
        by="Relative_SHAP_Importance",
        ascending=True
    )

    figure, axis = plt.subplots(
        figsize=(10, 7.5)
    )

    axis.barh(
        dataframe["Display_Label"],
        dataframe[
            "Relative_SHAP_Importance"
        ] * 100.0
    )

    axis.set_xlabel(
        "Relative Global TreeSHAP Importance (%)"
    )

    axis.set_ylabel(
        "Original Predictor"
    )

    axis.grid(
        axis="x",
        alpha=0.3
    )

    for row_index, value in enumerate(
        dataframe[
            "Relative_SHAP_Importance"
        ] * 100.0
    ):

        axis.text(
            value + 0.2,
            row_index,
            f"{value:.1f}%",
            va="center",
            fontsize=8
        )

    axis.set_title(
        "Top Original Predictors by Grouped TreeSHAP",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_6_grouped_treeshap_importance"
    )


# ============================================================
# FIGURE 7
# DEVELOPMENT VS TEMPORAL PERFORMANCE
# ============================================================

def create_temporal_stability():

    print(
        "\nGenerating Figure 7: "
        "Development versus Temporal Performance..."
    )

    dataframe = load_csv(
        DEVELOPMENT_TEMPORAL_COMPARISON_PATH,
        "Development-temporal comparison"
    )

    selected_metrics = [
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "Negative_Predictive_Value",
        "F1",
        "MCC"
    ]

    dataframe = dataframe[
        dataframe[
            "Metric"
        ].isin(
            selected_metrics
        )
    ].copy()

    dataframe["Display_Metric"] = (
        dataframe["Metric"]
        .str.replace(
            "_",
            " ",
            regex=False
        )
    )

    x_positions = np.arange(
        len(
            dataframe
        )
    )

    bar_width = 0.36

    figure, axis = plt.subplots(
        figsize=(12, 6.5)
    )

    axis.bar(
        x_positions - bar_width / 2,
        dataframe[
            "Development_OOF"
        ],
        width=bar_width,
        label="BRFSS 2023 OOF"
    )

    axis.bar(
        x_positions + bar_width / 2,
        dataframe[
            "Temporal_2024"
        ],
        width=bar_width,
        label="BRFSS 2024 temporal"
    )

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        dataframe[
            "Display_Metric"
        ],
        rotation=30,
        ha="right"
    )

    axis.set_ylim(
        0,
        1
    )

    axis.set_ylabel(
        "Metric Value"
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    axis.legend()

    axis.set_title(
        "Locked Operating-Point Temporal Stability",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_7_temporal_performance_stability"
    )


# ============================================================
# FIGURE 8
# SUBGROUP ROC-AUC FOREST PLOT
# ============================================================

def create_subgroup_forest_plot():

    print(
        "\nGenerating Figure 8: "
        "Subgroup ROC-AUC Forest Plot..."
    )

    dataframe = load_csv(
        SUBGROUP_CI_PATH,
        "Subgroup confidence intervals"
    )

    dataframe = dataframe[
        dataframe["Metric"]
        ==
        "ROC_AUC"
    ].copy()

    subgroup_order = [
        "Female",
        "Male",
        "18-44",
        "45-54",
        "55-64",
        "65-74",
        "75+",
        "White only, non-Hispanic",
        "Black only, non-Hispanic",
        "Hispanic",
        "Asian only, non-Hispanic",
        "American Indian or Alaska Native only",
        "Multiracial, non-Hispanic",
        "Other race only, non-Hispanic",
        "Native Hawaiian or Pacific Islander only",
        "Unknown or refused"
    ]

    ordering = {
        subgroup:
        index
        for index, subgroup in enumerate(
            subgroup_order
        )
    }

    dataframe["Order"] = dataframe[
        "Subgroup"
    ].map(
        ordering
    ).fillna(
        999
    )

    dataframe = dataframe.sort_values(
        by=[
            "Subgroup_Type",
            "Order"
        ]
    ).reset_index(
        drop=True
    )

    dataframe["Label"] = (
        dataframe["Subgroup_Type"]
        +
        ": "
        +
        dataframe["Subgroup"]
    )

    y_positions = np.arange(
        len(
            dataframe
        )
    )

    lower_error = (
        dataframe["Point_Estimate"]
        -
        dataframe["CI_Lower"]
    )

    upper_error = (
        dataframe["CI_Upper"]
        -
        dataframe["Point_Estimate"]
    )

    figure_height = max(
        8,
        len(
            dataframe
        ) * 0.48
    )

    figure, axis = plt.subplots(
        figsize=(
            11,
            figure_height
        )
    )

    axis.errorbar(
        dataframe[
            "Point_Estimate"
        ],
        y_positions,
        xerr=np.vstack(
            [
                lower_error,
                upper_error
            ]
        ),
        fmt="o",
        capsize=3,
        linewidth=1.2
    )

    axis.axvline(
        0.5,
        linestyle="--",
        linewidth=1,
        label="Chance"
    )

    axis.axvline(
        0.7611,
        linestyle=":",
        linewidth=1.3,
        label="Overall temporal ROC-AUC"
    )

    axis.set_yticks(
        y_positions
    )

    axis.set_yticklabels(
        dataframe[
            "Label"
        ]
    )

    axis.invert_yaxis()

    axis.set_xlim(
        0.45,
        1.0
    )

    axis.set_xlabel(
        "ROC-AUC with 95% Bootstrap Confidence Interval"
    )

    axis.grid(
        axis="x",
        alpha=0.3
    )

    axis.legend(
        loc="lower right"
    )

    axis.set_title(
        "Temporal Subgroup Discrimination",
        fontweight="bold"
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_8_subgroup_roc_auc_forest"
    )


# ============================================================
# FIGURE MANIFEST
# ============================================================

def create_figure_manifest():

    records = [
        {
            "Figure":
            "Figure 1",

            "Title":
            "CogniGuard-ML Framework",

            "Primary_Data_Source":
            "Methodological workflow",

            "Analysis_Type":
            "Framework diagram"
        },
        {
            "Figure":
            "Figure 2",

            "Title":
            "Temporal CV Model Comparison",

            "Primary_Data_Source":
            str(
                CV_RESULTS_PATH
            ),

            "Analysis_Type":
            "Development-only CV"
        },
        {
            "Figure":
            "Figure 3",

            "Title":
            "Threshold Optimization",

            "Primary_Data_Source":
            str(
                THRESHOLD_RESULTS_PATH
            ),

            "Analysis_Type":
            "Development OOF"
        },
        {
            "Figure":
            "Figure 4",

            "Title":
            "Development and Temporal ROC Curves",

            "Primary_Data_Source":
            (
                f"{OOF_PREDICTIONS_PATH}; "
                f"{TEMPORAL_PREDICTIONS_PATH}"
            ),

            "Analysis_Type":
            "Discrimination"
        },
        {
            "Figure":
            "Figure 5",

            "Title":
            "Development Calibration",

            "Primary_Data_Source":
            str(
                CALIBRATION_BINS_PATH
            ),

            "Analysis_Type":
            "Secondary calibration analysis"
        },
        {
            "Figure":
            "Figure 6",

            "Title":
            "Grouped TreeSHAP Importance",

            "Primary_Data_Source":
            str(
                GROUPED_SHAP_PATH
            ),

            "Analysis_Type":
            "Development-only explainability"
        },
        {
            "Figure":
            "Figure 7",

            "Title":
            "Temporal Performance Stability",

            "Primary_Data_Source":
            str(
                DEVELOPMENT_TEMPORAL_COMPARISON_PATH
            ),

            "Analysis_Type":
            "Locked temporal validation"
        },
        {
            "Figure":
            "Figure 8",

            "Title":
            "Subgroup ROC-AUC Forest Plot",

            "Primary_Data_Source":
            str(
                SUBGROUP_CI_PATH
            ),

            "Analysis_Type":
            "Temporal subgroup uncertainty"
        }
    ]

    manifest = pd.DataFrame(
        records
    )

    manifest.to_csv(
        OUTPUT_DIRECTORY
        /
        "figure_manifest.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "COGNIGUARD-ML PUBLICATION "
        "FIGURE GENERATOR"
    )

    print("=" * 70)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    create_framework_workflow()

    create_cv_model_comparison()

    create_threshold_profile()

    create_roc_curves()

    create_calibration_diagram()

    create_shap_importance()

    create_temporal_stability()

    create_subgroup_forest_plot()

    create_figure_manifest()

    print("\n" + "=" * 70)

    print(
        "PUBLICATION FIGURES GENERATED SUCCESSFULLY"
    )

    print("=" * 70)

    print(
        "\nOutput Directory:"
    )

    print(
        OUTPUT_DIRECTORY.resolve()
    )

    print(
        "\nGenerated Figures:"
    )

    for figure_number in range(
        1,
        9
    ):

        matching_files = sorted(
            OUTPUT_DIRECTORY.glob(
                f"figure_{figure_number}_*"
            )
        )

        for file_path in matching_files:

            print(
                file_path
            )

    print(
        "\nNo model was trained."
    )

    print(
        "No preprocessing component was fitted."
    )

    print(
        "No threshold was modified."
    )

    print(
        "Existing locked results were used only "
        "for visualization."
    )


if __name__ == "__main__":

    main()