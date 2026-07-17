"""
============================================================
CogniGuard-ML
Leakage-Resistant TreeSHAP Explainability
============================================================
"""

import os

import joblib
import numpy as np
import pandas as pd

from scipy import sparse


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "CIMEMLO1"
YEAR_COLUMN = "YEAR"

DEVELOPMENT_YEAR = 2023

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 10000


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


PIPELINE_PATH = (
    "results/models/"
    "temporal_optimized_lightgbm_pipeline.pkl"
)

MERGED_DATA_PATH = (
    "results/merged_dataset.csv"
)

OUTPUT_DIRECTORY = (
    "results/explainability"
)


# ============================================================
# ORIGINAL FEATURE MAPPING
# ============================================================

def identify_original_feature(
    transformed_feature_name
):

    feature_name = str(
        transformed_feature_name
    )

    continuous_prefix = "continuous__"
    categorical_prefix = "categorical__"

    if feature_name.startswith(
        continuous_prefix
    ):

        original_feature = feature_name.replace(
            continuous_prefix,
            "",
            1
        )

        if original_feature in CONTINUOUS_FEATURES:

            return original_feature

    if feature_name.startswith(
        categorical_prefix
    ):

        encoded_name = feature_name.replace(
            categorical_prefix,
            "",
            1
        )

        ordered_features = sorted(
            CATEGORICAL_FEATURES,
            key=len,
            reverse=True
        )

        for original_feature in ordered_features:

            if encoded_name == original_feature:

                return original_feature

            if encoded_name.startswith(
                original_feature + "_"
            ):

                return original_feature

    raise RuntimeError(
        "Unable to map transformed feature: "
        f"{feature_name}"
    )


# ============================================================
# STRATIFIED SAMPLE
# ============================================================

def create_stratified_sample(
    X,
    y,
    sample_size,
    random_state
):

    random_generator = np.random.RandomState(
        random_state
    )

    y_array = y.to_numpy()

    selected_indices = []

    classes = np.sort(
        np.unique(
            y_array
        )
    )

    allocated_count = 0

    for class_position, class_value in enumerate(
        classes
    ):

        class_indices = np.flatnonzero(
            y_array == class_value
        )

        if class_position < len(classes) - 1:

            class_sample_size = int(
                round(
                    sample_size
                    *
                    len(class_indices)
                    /
                    len(y_array)
                )
            )

            allocated_count += class_sample_size

        else:

            class_sample_size = (
                sample_size
                -
                allocated_count
            )

        sampled_class_indices = (
            random_generator.choice(
                class_indices,
                size=class_sample_size,
                replace=False
            )
        )

        selected_indices.extend(
            sampled_class_indices.tolist()
        )

    selected_indices = np.asarray(
        selected_indices,
        dtype=int
    )

    random_generator.shuffle(
        selected_indices
    )

    if len(selected_indices) != sample_size:

        raise RuntimeError(
            "Unexpected explainability sample size."
        )

    X_sample = X.iloc[
        selected_indices
    ].copy()

    y_sample = y.iloc[
        selected_indices
    ].copy()

    return (
        X_sample,
        y_sample,
        selected_indices
    )


# ============================================================
# NORMALIZE LIGHTGBM CONTRIBUTIONS
# ============================================================

def normalize_contributions(
    contribution_output,
    sample_count,
    feature_count
):

    print(
        "Contribution Output Type :",
        type(contribution_output)
    )

    contributions = contribution_output

    # --------------------------------------------------------
    # LIST / TUPLE OUTPUT
    # --------------------------------------------------------

    if isinstance(
        contributions,
        (list, tuple)
    ):

        print(
            "Detected list/tuple contribution output."
        )

        normalized_components = []

        for component in contributions:

            if sparse.issparse(
                component
            ):

                component = component.toarray()

            else:

                component = np.asarray(
                    component
                )

            if component.ndim >= 2:

                normalized_components.append(
                    component
                )

        if len(normalized_components) == 0:

            raise RuntimeError(
                "No valid contribution matrix found."
            )

        if len(normalized_components) > 1:

            contributions = normalized_components[1]

        else:

            contributions = normalized_components[0]

    # --------------------------------------------------------
    # SPARSE OUTPUT
    # --------------------------------------------------------

    if sparse.issparse(
        contributions
    ):

        print(
            "Detected SciPy sparse contribution matrix."
        )

        print(
            "Sparse Contribution Shape :",
            contributions.shape
        )

        contributions = contributions.toarray()

    # --------------------------------------------------------
    # NUMPY CONVERSION
    # --------------------------------------------------------

    contributions = np.asarray(
        contributions,
        dtype=np.float64
    )

    print(
        "Native Contribution Shape :",
        contributions.shape
    )

    print(
        "Native Contribution Dimensions :",
        contributions.ndim
    )

    # --------------------------------------------------------
    # 3D OUTPUT
    # --------------------------------------------------------

    if contributions.ndim == 3:

        shape = contributions.shape

        if (
            shape[0] == sample_count
            and
            shape[1] in {
                feature_count,
                feature_count + 1
            }
        ):

            class_index = (
                1
                if shape[2] > 1
                else 0
            )

            contributions = contributions[
                :,
                :,
                class_index
            ]

        elif (
            shape[0] == sample_count
            and
            shape[2] in {
                feature_count,
                feature_count + 1
            }
        ):

            class_index = (
                1
                if shape[1] > 1
                else 0
            )

            contributions = contributions[
                :,
                class_index,
                :
            ]

        elif (
            shape[1] == sample_count
            and
            shape[2] in {
                feature_count,
                feature_count + 1
            }
        ):

            class_index = (
                1
                if shape[0] > 1
                else 0
            )

            contributions = contributions[
                class_index,
                :,
                :
            ]

        else:

            raise RuntimeError(
                "Unsupported 3D contribution shape: "
                f"{shape}"
            )

    # --------------------------------------------------------
    # VERIFY 2D
    # --------------------------------------------------------

    if contributions.ndim != 2:

        raise RuntimeError(
            "Contribution output must be 2D. "
            f"Received shape: {contributions.shape}"
        )

    # --------------------------------------------------------
    # TRANSPOSED OUTPUT
    # --------------------------------------------------------

    if (
        contributions.shape[1] == sample_count
        and
        contributions.shape[0]
        in {
            feature_count,
            feature_count + 1
        }
    ):

        contributions = contributions.T

    # --------------------------------------------------------
    # SAMPLE VERIFICATION
    # --------------------------------------------------------

    if contributions.shape[0] != sample_count:

        raise RuntimeError(
            "Contribution sample count mismatch."
        )

    # --------------------------------------------------------
    # FEATURE CONTRIBUTIONS + BIAS
    # --------------------------------------------------------

    if contributions.shape[1] == feature_count + 1:

        print(
            "Detected LightGBM expected-value column."
        )

        feature_contributions = contributions[
            :,
            :-1
        ]

        expected_values = contributions[
            :,
            -1
        ]

    elif contributions.shape[1] == feature_count:

        print(
            "No expected-value column detected."
        )

        feature_contributions = contributions

        expected_values = np.full(
            sample_count,
            np.nan,
            dtype=np.float64
        )

    else:

        raise RuntimeError(
            "Contribution feature count mismatch. "
            f"Expected {feature_count} or "
            f"{feature_count + 1}; received "
            f"{contributions.shape[1]}."
        )

    expected_shape = (
        sample_count,
        feature_count
    )

    if feature_contributions.shape != expected_shape:

        raise RuntimeError(
            "Final contribution shape mismatch. "
            f"Expected {expected_shape}; received "
            f"{feature_contributions.shape}."
        )

    if not np.all(
        np.isfinite(
            feature_contributions
        )
    ):

        raise RuntimeError(
            "Non-finite feature contributions detected."
        )

    print(
        "Contribution normalization successful."
    )

    return (
        feature_contributions,
        expected_values
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print(
        "COGNIGUARD-ML TREESHAP EXPLAINABILITY"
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

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps[
        "model"
    ]

    if not hasattr(
        model,
        "booster_"
    ):

        raise RuntimeError(
            "Fitted LightGBM booster not found."
        )

    booster = model.booster_

    print(
        "Locked pipeline loaded successfully."
    )

    # ========================================================
    # LOAD DEVELOPMENT COHORT
    # ========================================================

    print(
        "\nLoading BRFSS 2023 Development Cohort..."
    )

    dataframe = pd.read_csv(
        MERGED_DATA_PATH,
        usecols=[
            *FEATURES,
            TARGET,
            YEAR_COLUMN
        ]
    )

    development = dataframe[
        (
            dataframe[YEAR_COLUMN]
            ==
            DEVELOPMENT_YEAR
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
    ].astype(
        int
    ).reset_index(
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
        "\nBRFSS 2024 will NOT be used "
        "for explainability ranking."
    )

    # ========================================================
    # STRATIFIED SAMPLE
    # ========================================================

    print(
        "\nCreating Stratified Explainability Sample..."
    )

    (
        X_sample,
        y_sample,
        sampled_indices
    ) = create_stratified_sample(
        X=X,
        y=y,
        sample_size=SHAP_SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

    print(
        "Explainability Sample Shape :",
        X_sample.shape
    )

    print(
        "\nExplainability Sample Target Distribution"
    )

    print(
        y_sample.value_counts().sort_index()
    )

    # ========================================================
    # PREPROCESS SAMPLE
    # ========================================================

    print(
        "\nTransforming Sample with Locked Preprocessor..."
    )

    X_transformed = preprocessor.transform(
        X_sample
    )

    transformed_feature_names = np.asarray(
        preprocessor.get_feature_names_out(),
        dtype=object
    )

    sample_count = X_transformed.shape[0]

    feature_count = X_transformed.shape[1]

    print(
        "Transformed Sample Shape :",
        X_transformed.shape
    )

    print(
        "Transformed Feature Count :",
        feature_count
    )

    if feature_count != len(
        transformed_feature_names
    ):

        raise RuntimeError(
            "Transformed feature-name count mismatch."
        )

    # ========================================================
    # TREESHAP CONTRIBUTIONS
    # ========================================================

    print(
        "\nCalculating Native LightGBM "
        "TreeSHAP Contributions..."
    )

    contribution_output = booster.predict(
        X_transformed,
        pred_contrib=True
    )

    (
        shap_values,
        expected_values
    ) = normalize_contributions(
        contribution_output=contribution_output,
        sample_count=sample_count,
        feature_count=feature_count
    )

    print(
        "Final TreeSHAP Feature Shape :",
        shap_values.shape
    )

    # ========================================================
    # ADDITIVITY VERIFICATION
    # ========================================================

    print(
        "\nVerifying TreeSHAP Additivity..."
    )

    if np.all(
        np.isfinite(
            expected_values
        )
    ):

        raw_scores = np.asarray(
            booster.predict(
                X_transformed,
                raw_score=True
            )
        ).reshape(-1)

        reconstructed_scores = (
            shap_values.sum(
                axis=1
            )
            +
            expected_values
        )

        additivity_errors = np.abs(
            raw_scores
            -
            reconstructed_scores
        )

        maximum_additivity_error = float(
            np.max(
                additivity_errors
            )
        )

        mean_additivity_error = float(
            np.mean(
                additivity_errors
            )
        )

        print(
            "Maximum Additivity Error :",
            f"{maximum_additivity_error:.12f}"
        )

        print(
            "Mean Additivity Error    :",
            f"{mean_additivity_error:.12f}"
        )

        if maximum_additivity_error > 1e-6:

            raise RuntimeError(
                "TreeSHAP additivity verification failed."
            )

        print(
            "TreeSHAP additivity verified successfully."
        )

    else:

        maximum_additivity_error = np.nan

        mean_additivity_error = np.nan

        print(
            "Additivity verification skipped."
        )

    # ========================================================
    # FEATURE MAPPING
    # ========================================================

    print(
        "\nMapping Transformed Features "
        "to Original Predictors..."
    )

    original_feature_mapping = [
        identify_original_feature(
            feature_name
        )
        for feature_name
        in transformed_feature_names
    ]

    mapping_array = np.asarray(
        original_feature_mapping,
        dtype=object
    )

    missing_features = [
        feature
        for feature in FEATURES
        if feature not in set(
            original_feature_mapping
        )
    ]

    if missing_features:

        raise RuntimeError(
            "Missing original feature mappings: "
            f"{missing_features}"
        )

    print(
        "Feature mapping verified successfully."
    )

    print(
        "Mapped Original Predictor Count :",
        len(
            set(
                original_feature_mapping
            )
        )
    )

    # ========================================================
    # ENCODED FEATURE IMPORTANCE
    # ========================================================

    print(
        "\nCalculating Encoded Feature Importance..."
    )

    encoded_importance = pd.DataFrame({
        "Transformed_Feature":
        transformed_feature_names,

        "Original_Feature":
        original_feature_mapping,

        "Mean_Absolute_SHAP":
        np.mean(
            np.abs(
                shap_values
            ),
            axis=0
        ),

        "Median_Absolute_SHAP":
        np.median(
            np.abs(
                shap_values
            ),
            axis=0
        ),

        "Mean_Signed_SHAP":
        np.mean(
            shap_values,
            axis=0
        )
    })

    encoded_importance = (
        encoded_importance
        .sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    encoded_importance.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(encoded_importance) + 1
        )
    )

    # ========================================================
    # ORIGINAL PREDICTOR IMPORTANCE
    # ========================================================

    print(
        "\nAggregating TreeSHAP Importance "
        "to Original Predictor Level..."
    )

    grouped_records = []

    for original_feature in FEATURES:

        feature_indices = np.flatnonzero(
            mapping_array == original_feature
        )

        if len(feature_indices) == 0:

            raise RuntimeError(
                "No encoded components found for "
                f"{original_feature}."
            )

        absolute_grouped_contribution = np.sum(
            np.abs(
                shap_values[
                    :,
                    feature_indices
                ]
            ),
            axis=1
        )

        signed_grouped_contribution = np.sum(
            shap_values[
                :,
                feature_indices
            ],
            axis=1
        )

        grouped_records.append({
            "Original_Feature":
            original_feature,

            "Encoded_Component_Count":
            len(feature_indices),

            "Mean_Grouped_Absolute_SHAP":
            np.mean(
                absolute_grouped_contribution
            ),

            "Median_Grouped_Absolute_SHAP":
            np.median(
                absolute_grouped_contribution
            ),

            "Mean_Grouped_Signed_SHAP":
            np.mean(
                signed_grouped_contribution
            )
        })

    grouped_importance = pd.DataFrame(
        grouped_records
    )

    grouped_importance = (
        grouped_importance
        .sort_values(
            "Mean_Grouped_Absolute_SHAP",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    grouped_importance.insert(
        0,
        "Rank",
        np.arange(
            1,
            len(grouped_importance) + 1
        )
    )

    total_importance = grouped_importance[
        "Mean_Grouped_Absolute_SHAP"
    ].sum()

    grouped_importance[
        "Relative_SHAP_Importance"
    ] = (
        grouped_importance[
            "Mean_Grouped_Absolute_SHAP"
        ]
        /
        total_importance
    )

    grouped_importance[
        "Cumulative_Relative_SHAP_Importance"
    ] = grouped_importance[
        "Relative_SHAP_Importance"
    ].cumsum()

    # ========================================================
    # AUDIT REPORTS
    # ========================================================

    feature_mapping_report = pd.DataFrame({
        "Transformed_Feature":
        transformed_feature_names,

        "Original_Feature":
        original_feature_mapping
    })

    sample_audit = pd.DataFrame({
        "Development_Row_Index":
        sampled_indices,

        "True_Target":
        y_sample.to_numpy(),

        "Random_State":
        RANDOM_STATE,

        "Development_Cohort":
        "BRFSS 2023",

        "Temporal_Validation_Used":
        False
    })

    metadata = pd.DataFrame([
        {
            "Framework":
            "CogniGuard-ML",

            "Model":
            "Optimized LightGBM",

            "Explanation_Method":
            "LightGBM Native TreeSHAP Contributions",

            "Contribution_Interface":
            "booster.predict(pred_contrib=True)",

            "Development_Cohort":
            "BRFSS 2023",

            "Temporal_Validation_Cohort":
            "BRFSS 2024",

            "Temporal_Validation_Used_For_SHAP":
            False,

            "Explainability_Sample_Size":
            SHAP_SAMPLE_SIZE,

            "Sampling_Strategy":
            "Proportionally Stratified Random Sampling",

            "Random_State":
            RANDOM_STATE,

            "Original_Predictor_Count":
            len(FEATURES),

            "Transformed_Feature_Count":
            feature_count,

            "Maximum_Additivity_Error":
            maximum_additivity_error,

            "Mean_Additivity_Error":
            mean_additivity_error,

            "Model_Modified":
            False,

            "Threshold_Modified":
            False
        }
    ])

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    encoded_importance.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "encoded_feature_shap_importance.csv"
        ),
        index=False
    )

    grouped_importance.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "grouped_original_feature_shap_importance.csv"
        ),
        index=False
    )

    feature_mapping_report.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "transformed_to_original_feature_mapping.csv"
        ),
        index=False
    )

    sample_audit.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "shap_sample_audit.csv"
        ),
        index=False
    )

    metadata.to_csv(
        os.path.join(
            OUTPUT_DIRECTORY,
            "shap_analysis_metadata.csv"
        ),
        index=False
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "TOP ORIGINAL PREDICTORS BY GROUPED TREESHAP"
    )

    print("=" * 60)

    print(
        grouped_importance[
            [
                "Rank",
                "Original_Feature",
                "Encoded_Component_Count",
                "Mean_Grouped_Absolute_SHAP",
                "Relative_SHAP_Importance",
                "Cumulative_Relative_SHAP_Importance"
            ]
        ]
        .head(15)
        .to_string(
            index=False
        )
    )

    print("\n" + "=" * 60)

    print(
        "TOP ENCODED FEATURES BY TREESHAP"
    )

    print("=" * 60)

    print(
        encoded_importance
        .head(20)
        .to_string(
            index=False
        )
    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 60)

    print(
        "TREESHAP EXPLAINABILITY COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(
        "\nSaved Files"
    )

    print(
        "1. results/explainability/"
        "encoded_feature_shap_importance.csv"
    )

    print(
        "2. results/explainability/"
        "grouped_original_feature_shap_importance.csv"
    )

    print(
        "3. results/explainability/"
        "transformed_to_original_feature_mapping.csv"
    )

    print(
        "4. results/explainability/"
        "shap_sample_audit.csv"
    )

    print(
        "5. results/explainability/"
        "shap_analysis_metadata.csv"
    )

    print(
        "\nBRFSS 2023 was used for explainability."
    )

    print(
        "BRFSS 2024 remained isolated."
    )

    print(
        "The locked model was NOT modified."
    )

    print(
        "The locked threshold was NOT modified."
    )


if __name__ == "__main__":

    main()