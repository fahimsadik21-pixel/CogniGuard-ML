"""
==========================================================
CogniGuard-ML

Temporal Validation Audit Runner

Purpose:
Audit dataset provenance and source-year availability
before constructing the leakage-resistant temporal
development and validation architecture.

Author:
SK Fahim Sadik
==========================================================
"""

import os

import pandas as pd


TARGET = "CIMEMLO1"


def main():

    print("=" * 60)

    print("TEMPORAL VALIDATION AUDIT")

    print("=" * 60)

    # ======================================================
    # Output Directory
    # ======================================================

    os.makedirs(

        "results/reports",

        exist_ok=True

    )

    # ======================================================
    # Load Merged Dataset
    # ======================================================

    print("\nLoading Merged Dataset...")

    df = pd.read_csv(

        "results/merged_dataset.csv"

    )

    print(

        "Dataset Shape :",

        df.shape

    )

    # ======================================================
    # Inspect Potential Year / Provenance Columns
    # ======================================================

    keywords = [

        "YEAR",

        "SOURCE",

        "CYCLE",

        "WAVE",

        "SURVEY"

    ]

    candidate_columns = [

        column

        for column in df.columns

        if any(

            keyword in column.upper()

            for keyword in keywords

        )

    ]

    print("\nPotential Temporal / Provenance Columns")

    print("=" * 60)

    if candidate_columns:

        for column in candidate_columns:

            print(column)

    else:

        print(

            "No obvious temporal or provenance column found."

        )

    # ======================================================
    # Candidate Column Analysis
    # ======================================================

    audit_records = []

    for column in candidate_columns:

        unique_count = df[column].nunique(

            dropna=False

        )

        missing_count = df[column].isna().sum()

        missing_percentage = (

            missing_count / len(df)

        ) * 100

        unique_values = (

            df[column]

            .dropna()

            .unique()

            .tolist()

        )

        audit_records.append(

            {

                "Column": column,

                "Unique_Count": unique_count,

                "Missing_Count": missing_count,

                "Missing_Percentage":
                missing_percentage,

                "Sample_Unique_Values":
                str(
                    unique_values[:20]
                )

            }

        )

        print(

            f"\nColumn : {column}"

        )

        print(

            f"Unique Values : {unique_count}"

        )

        print(

            f"Missing Values : {missing_count}"

        )

        print(

            "Sample Values :",

            unique_values[:20]

        )

        print("\nValue Counts")

        print(

            df[column]

            .value_counts(

                dropna=False

            )

            .head(20)

        )

    # ======================================================
    # Save Temporal Audit
    # ======================================================

    audit_dataframe = pd.DataFrame(

        audit_records

    )

    audit_dataframe.to_csv(

        "results/reports/"
        "temporal_provenance_audit.csv",

        index=False

    )

    # ======================================================
    # Target Availability by Candidate Column
    # ======================================================

    if TARGET in df.columns:

        target_df = df[

            df[TARGET].isin(

                [1, 2]

            )

        ].copy()

        print(

            "\nEligible Target Records :",

            len(target_df)

        )

        target_records = []

        for column in candidate_columns:

            grouped = (

                target_df

                .groupby(

                    column,

                    dropna=False

                )[TARGET]

                .agg(

                    Total="count",

                    Positive=lambda x: (

                        x == 1

                    ).sum(),

                    Negative=lambda x: (

                        x == 2

                    ).sum()

                )

                .reset_index()

            )

            grouped[

                "Positive_Prevalence"

            ] = (

                grouped["Positive"]

                / grouped["Total"]

            )

            grouped.insert(

                0,

                "Temporal_Column",

                column

            )

            target_records.append(

                grouped

            )

            print(

                f"\nTarget Distribution by {column}"

            )

            print("=" * 60)

            print(

                grouped.to_string(

                    index=False

                )

            )

        if target_records:

            target_audit = pd.concat(

                target_records,

                ignore_index=True

            )

            target_audit.to_csv(

                "results/reports/"
                "temporal_target_distribution.csv",

                index=False

            )

    # ======================================================
    # Completion
    # ======================================================

    print("\n" + "=" * 60)

    print("TEMPORAL AUDIT COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("\nSaved Files")

    print(

        "1. results/reports/"
        "temporal_provenance_audit.csv"

    )

    print(

        "2. results/reports/"
        "temporal_target_distribution.csv "
        "(if temporal columns exist)"

    )


if __name__ == "__main__":

    main()