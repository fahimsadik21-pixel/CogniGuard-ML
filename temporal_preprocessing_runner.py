"""
==========================================================
CogniGuard-ML

Temporal Preprocessing Runner

Purpose:
Construct leakage-resistant 2023 development and
2024 temporal validation datasets.

Preprocessing is fitted exclusively on 2023 data.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import joblib
import pandas as pd

from src.preprocessing.temporal_preprocessor import (
    TemporalPreprocessor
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

    print("LEAKAGE-RESISTANT TEMPORAL PREPROCESSING")

    print("=" * 60)

    # ======================================================
    # Output Directories
    # ======================================================

    os.makedirs(

        "results/temporal",

        exist_ok=True

    )

    os.makedirs(

        "results/models",

        exist_ok=True

    )

    os.makedirs(

        "results/reports",

        exist_ok=True

    )

    # ======================================================
    # Load Merged Dataset
    # ======================================================

    print("\nLoading Merged Dataset...")

    dataframe = pd.read_csv(

        "results/merged_dataset.csv"

    )

    print(

        "Merged Dataset Shape :",

        dataframe.shape

    )

    # ======================================================
    # Initialize Temporal Preprocessor
    # ======================================================

    preprocessor = TemporalPreprocessor(

        target=TARGET,

        year_column=YEAR_COLUMN,

        features=FEATURES,

        continuous_features=CONTINUOUS_FEATURES,

        categorical_features=CATEGORICAL_FEATURES,

        development_year=2023,

        validation_year=2024

    )

    # ======================================================
    # Create Temporal Cohorts
    # ======================================================

    print("\nCreating Temporal Cohorts...")

    development, validation = (

        preprocessor.create_temporal_cohorts(

            dataframe

        )

    )

    print(

        "2023 Development Cohort :",

        development.shape

    )

    print(

        "2024 Validation Cohort  :",

        validation.shape

    )

    # ======================================================
    # Fit on Development Cohort Only
    # ======================================================

    print(

        "\nFitting preprocessing on 2023 development cohort..."

    )

    X_development, y_development = (

        preprocessor.fit_transform(

            development

        )

    )

    # ======================================================
    # Transform Temporal Validation Cohort
    # ======================================================

    print(

        "Transforming 2024 temporal validation cohort..."

    )

    X_temporal, y_temporal = (

        preprocessor.transform(

            validation

        )

    )

    # ======================================================
    # Quality Verification
    # ======================================================

    print("\n" + "=" * 60)

    print("TEMPORAL DATA QUALITY VERIFICATION")

    print("=" * 60)

    print(

        "\nDevelopment Feature Shape :",

        X_development.shape

    )

    print(

        "Development Target Shape  :",

        y_development.shape

    )

    print(

        "Temporal Feature Shape    :",

        X_temporal.shape

    )

    print(

        "Temporal Target Shape     :",

        y_temporal.shape

    )

    print(

        "\nDevelopment Missing Values :",

        int(

            X_development.isna().sum().sum()

        )

    )

    print(

        "Temporal Missing Values    :",

        int(

            X_temporal.isna().sum().sum()

        )

    )

    print(

        "\nFeature Alignment :",

        list(X_development.columns)

        == list(X_temporal.columns)

    )

    print("\nDevelopment Target Distribution")

    print(

        y_development.value_counts(

            sort=False

        )

    )

    print("\nTemporal Target Distribution")

    print(

        y_temporal.value_counts(

            sort=False

        )

    )

    # ======================================================
    # Save Development Data
    # ======================================================

    X_development.to_csv(

        "results/temporal/"
        "X_development_2023.csv",

        index=False

    )

    y_development.to_csv(

        "results/temporal/"
        "y_development_2023.csv",

        index=False,

        header=True

    )

    # ======================================================
    # Save Temporal Validation Data
    # ======================================================

    X_temporal.to_csv(

        "results/temporal/"
        "X_temporal_2024.csv",

        index=False

    )

    y_temporal.to_csv(

        "results/temporal/"
        "y_temporal_2024.csv",

        index=False,

        header=True

    )

    # ======================================================
    # Save Fitted Preprocessor
    # ======================================================

    joblib.dump(

        preprocessor,

        "results/models/"
        "temporal_preprocessor.pkl"

    )

    # ======================================================
    # Save Preprocessing Audit
    # ======================================================

    audit = pd.DataFrame(

        [

            {

                "Development_Year": 2023,

                "Temporal_Validation_Year": 2024,

                "Development_Samples":
                len(X_development),

                "Temporal_Samples":
                len(X_temporal),

                "Encoded_Features":
                X_development.shape[1],

                "Development_Missing":
                int(
                    X_development
                    .isna()
                    .sum()
                    .sum()
                ),

                "Temporal_Missing":
                int(
                    X_temporal
                    .isna()
                    .sum()
                    .sum()
                ),

                "Feature_Alignment":
                list(X_development.columns)
                == list(X_temporal.columns),

                "Preprocessing_Fit_Cohort":
                "BRFSS 2023 only"

            }

        ]

    )

    audit.to_csv(

        "results/reports/"
        "temporal_preprocessing_audit.csv",

        index=False

    )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print(

        "TEMPORAL PREPROCESSING COMPLETED SUCCESSFULLY"

    )

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/temporal/"
        "X_development_2023.csv"

    )

    print(

        "2. results/temporal/"
        "y_development_2023.csv"

    )

    print(

        "3. results/temporal/"
        "X_temporal_2024.csv"

    )

    print(

        "4. results/temporal/"
        "y_temporal_2024.csv"

    )

    print(

        "5. results/models/"
        "temporal_preprocessor.pkl"

    )

    print(

        "6. results/reports/"
        "temporal_preprocessing_audit.csv"

    )

    print(

        "\nPreprocessing was fitted on BRFSS 2023 only."

    )

    print(

        "BRFSS 2024 remains reserved for temporal validation."

    )


if __name__ == "__main__":

    main()