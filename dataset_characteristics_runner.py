"""
============================================================
CogniGuard-ML

Dataset Characteristics Table Generator
============================================================

Purpose
-------
Generate publication-oriented descriptive characteristics
for:

- BRFSS 2023 development cohort
- BRFSS 2024 temporal validation cohort

Outputs are unweighted descriptive counts and percentages.

No model is trained.
No preprocessing is fitted.
No threshold is modified.
============================================================
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "CIMEMLO1"

YEAR_COLUMN = "YEAR"

DEVELOPMENT_YEAR = 2023

VALIDATION_YEAR = 2024

MERGED_DATA_PATH = (
    "results/merged_dataset.csv"
)

OUTPUT_DIRECTORY = (
    "results/final_report"
)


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


COHORT_ORDER = [
    "BRFSS 2023 Development",
    "BRFSS 2024 Temporal Validation"
]


# ============================================================
# CATEGORY LABELS
# ============================================================

SEX_LABELS = {
    1: "Male",
    2: "Female"
}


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


MARITAL_LABELS = {
    1: "Married",
    2: "Divorced",
    3: "Widowed",
    4: "Separated",
    5: "Never married",
    6: "Member of unmarried couple",
    9: "Unknown or refused"
}


EDUCATION_LABELS = {
    1: "Never attended school or kindergarten only",
    2: "Elementary education",
    3: "Some high school",
    4: "High school graduate",
    5: "Some college or technical school",
    6: "College graduate",
    9: "Unknown or refused"
}


EMPLOYMENT_LABELS = {
    1: "Employed for wages",
    2: "Self-employed",
    3: "Out of work for 1 year or more",
    4: "Out of work for less than 1 year",
    5: "Homemaker",
    6: "Student",
    7: "Retired",
    8: "Unable to work",
    9: "Unknown or refused"
}


GENERAL_HEALTH_LABELS = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor",
    7: "Unknown",
    9: "Refused"
}


YES_NO_LABELS = {
    1: "Yes",
    2: "No",
    7: "Unknown",
    9: "Refused"
}


DIABETES_LABELS = {
    1: "Yes",
    2: "Yes, during pregnancy only",
    3: "No",
    4: "Prediabetes or borderline diabetes",
    7: "Unknown",
    9: "Refused"
}


PHYSICAL_ACTIVITY_LABELS = {
    1: "Physically active",
    2: "Not physically active",
    9: "Unknown"
}


SMOKING_LABELS = {
    1: "Smoked at least 100 cigarettes",
    2: "Did not smoke at least 100 cigarettes",
    7: "Unknown",
    9: "Refused"
}


INCOME_LABELS = {
    1: "Less than $10,000",
    2: "$10,000 to less than $15,000",
    3: "$15,000 to less than $20,000",
    4: "$20,000 to less than $25,000",
    5: "$25,000 to less than $35,000",
    6: "$35,000 to less than $50,000",
    7: "$50,000 to less than $75,000",
    8: "$75,000 to less than $100,000",
    9: "$100,000 to less than $150,000",
    10: "$150,000 to less than $200,000",
    11: "$200,000 or more",
    77: "Unknown",
    99: "Refused"
}


CATEGORICAL_VARIABLES = {
    "SEXVAR": {
        "Display_Name": "Sex",
        "Labels": SEX_LABELS
    },

    "_RACE": {
        "Display_Name": "Race/ethnicity",
        "Labels": RACE_LABELS
    },

    "MARITAL": {
        "Display_Name": "Marital status",
        "Labels": MARITAL_LABELS
    },

    "EDUCA": {
        "Display_Name": "Education",
        "Labels": EDUCATION_LABELS
    },

    "INCOME3": {
        "Display_Name": "Annual household income",
        "Labels": INCOME_LABELS
    },

    "EMPLOY1": {
        "Display_Name": "Employment status",
        "Labels": EMPLOYMENT_LABELS
    },

    "_TOTINDA": {
        "Display_Name": "Leisure-time physical activity",
        "Labels": PHYSICAL_ACTIVITY_LABELS
    },

    "SMOKE100": {
        "Display_Name": "Lifetime smoking exposure",
        "Labels": SMOKING_LABELS
    },

    "GENHLTH": {
        "Display_Name": "General health",
        "Labels": GENERAL_HEALTH_LABELS
    },

    "DIABETE4": {
        "Display_Name": "Diabetes status",
        "Labels": DIABETES_LABELS
    },

    "CHCKDNY2": {
        "Display_Name": "Chronic kidney disease",
        "Labels": YES_NO_LABELS
    },

    "CVDCRHD4": {
        "Display_Name": "Coronary heart disease",
        "Labels": YES_NO_LABELS
    },

    "CVDSTRK3": {
        "Display_Name": "Stroke history",
        "Labels": YES_NO_LABELS
    },

    "CHCCOPD3": {
        "Display_Name": "COPD history",
        "Labels": YES_NO_LABELS
    },

    "HAVARTH4": {
        "Display_Name": "Arthritis history",
        "Labels": YES_NO_LABELS
    }
}


# ============================================================
# BASIC HELPERS
# ============================================================

def numeric_series(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def format_count_percent(
    count,
    denominator
):

    if denominator <= 0:

        return "0 (0.0%)"

    percentage = (

        count

        /

        denominator

        *

        100.0

    )

    return (

        f"{int(count):,} "
        f"({percentage:.1f}%)"

    )


def format_mean_sd(series):

    valid = numeric_series(

        series

    ).dropna()

    if valid.empty:

        return "NA"

    return (

        f"{valid.mean():.2f} "
        f"({valid.std(ddof=1):.2f})"

    )


def format_median_iqr(series):

    valid = numeric_series(

        series

    ).dropna()

    if valid.empty:

        return "NA"

    first_quartile = valid.quantile(

        0.25

    )

    median = valid.quantile(

        0.50

    )

    third_quartile = valid.quantile(

        0.75

    )

    return (

        f"{median:.2f} "
        f"[{first_quartile:.2f}, "
        f"{third_quartile:.2f}]"

    )


# ============================================================
# VARIABLE CLEANING
# ============================================================

def clean_age(series):

    age = numeric_series(

        series

    )

    age = age.where(

        age.between(

            18,

            80

        )

    )

    return age


def clean_bmi(series):

    bmi = numeric_series(

        series

    )

    valid = bmi.dropna()

    if (

        not valid.empty

        and

        valid.median() > 100

    ):

        bmi = bmi / 100.0

    bmi = bmi.where(

        bmi.between(

            10,

            100

        )

    )

    return bmi


def clean_health_days(series):

    values = numeric_series(

        series

    )

    values = values.replace({

        88: 0,

        77: np.nan,

        99: np.nan

    })

    values = values.where(

        values.between(

            0,

            30

        )

    )

    return values


def clean_alcohol_measure(series):

    values = numeric_series(

        series

    )

    values = values.replace({

        77700: np.nan,

        99900: np.nan,

        777: np.nan,

        999: np.nan,

        77: np.nan,

        99: np.nan

    })

    return values


# ============================================================
# COHORT CONSTRUCTION
# ============================================================

def create_cohorts(dataframe):

    eligible = dataframe[

        dataframe[TARGET].isin(

            [1, 2]

        )

    ].copy()

    eligible[TARGET] = eligible[

        TARGET

    ].map({

        1: 1,

        2: 0

    })

    eligible[YEAR_COLUMN] = pd.to_numeric(

        eligible[YEAR_COLUMN],

        errors="coerce"

    )

    development = eligible[

        eligible[YEAR_COLUMN]

        ==

        DEVELOPMENT_YEAR

    ].copy()

    temporal = eligible[

        eligible[YEAR_COLUMN]

        ==

        VALIDATION_YEAR

    ].copy()

    development = development.reset_index(

        drop=True

    )

    temporal = temporal.reset_index(

        drop=True

    )

    return {

        COHORT_ORDER[0]:

        development,

        COHORT_ORDER[1]:

        temporal

    }


# ============================================================
# OVERALL COHORT SUMMARY
# ============================================================

def create_overall_summary(cohorts):

    records = []

    for cohort_name, cohort in cohorts.items():

        sample_size = len(

            cohort

        )

        positive_count = int(

            cohort[TARGET].sum()

        )

        negative_count = (

            sample_size

            -

            positive_count

        )

        records.append({

            "Cohort":
            cohort_name,

            "Year":
            DEVELOPMENT_YEAR
            if "2023" in cohort_name
            else VALIDATION_YEAR,

            "Sample_Size":
            sample_size,

            "Positive_Count":
            positive_count,

            "Negative_Count":
            negative_count,

            "Positive_Prevalence":
            positive_count / sample_size,

            "Positive_Prevalence_Percent":
            positive_count / sample_size * 100.0,

            "Missing_Target_Count":
            int(

                cohort[TARGET].isna().sum()

            )

        })

    return pd.DataFrame(

        records

    )


# ============================================================
# CONTINUOUS CHARACTERISTICS
# ============================================================

def create_continuous_summary(cohorts):

    variable_cleaners = {

        "_AGE80": {

            "Display_Name":

            "Age, years",

            "Cleaner":

            clean_age

        },

        "_BMI5": {

            "Display_Name":

            "Body mass index, kg/m²",

            "Cleaner":

            clean_bmi

        },

        "PHYSHLTH": {

            "Display_Name":

            "Physically unhealthy days, past 30 days",

            "Cleaner":

            clean_health_days

        },

        "MENTHLTH": {

            "Display_Name":

            "Mentally unhealthy days, past 30 days",

            "Cleaner":

            clean_health_days

        },

        "ALCDAY4": {

            "Display_Name":

            "Alcohol-use derived measure",

            "Cleaner":

            clean_alcohol_measure

        }

    }

    records = []

    for variable, configuration in (

        variable_cleaners.items()

    ):

        for cohort_name, cohort in cohorts.items():

            cleaned = configuration[

                "Cleaner"

            ](

                cohort[variable]

            )

            valid = cleaned.dropna()

            records.append({

                "Variable":
                variable,

                "Characteristic":
                configuration[

                    "Display_Name"

                ],

                "Cohort":
                cohort_name,

                "Total_N":
                len(cohort),

                "Valid_N":
                len(valid),

                "Missing_N":
                int(

                    cleaned.isna().sum()

                ),

                "Mean":
                valid.mean()
                if not valid.empty
                else np.nan,

                "Standard_Deviation":
                valid.std(ddof=1)
                if len(valid) > 1
                else np.nan,

                "Median":
                valid.median()
                if not valid.empty
                else np.nan,

                "Q1":
                valid.quantile(0.25)
                if not valid.empty
                else np.nan,

                "Q3":
                valid.quantile(0.75)
                if not valid.empty
                else np.nan,

                "Minimum":
                valid.min()
                if not valid.empty
                else np.nan,

                "Maximum":
                valid.max()
                if not valid.empty
                else np.nan

            })

    return pd.DataFrame(

        records

    )


# ============================================================
# CATEGORICAL CHARACTERISTICS
# ============================================================

def create_categorical_summary(cohorts):

    records = []

    for variable, configuration in (

        CATEGORICAL_VARIABLES.items()

    ):

        labels = configuration[

            "Labels"

        ]

        for cohort_name, cohort in cohorts.items():

            values = numeric_series(

                cohort[variable]

            )

            denominator = len(

                cohort

            )

            observed_codes = sorted(

                values
                .dropna()
                .unique()
                .tolist()

            )

            known_codes = list(

                labels.keys()

            )

            all_codes = sorted(

                set(

                    observed_codes

                ).union(

                    known_codes

                )

            )

            for code in all_codes:

                count = int(

                    (

                        values

                        ==

                        code

                    ).sum()

                )

                if (

                    count == 0

                    and

                    code not in observed_codes

                ):

                    continue

                label = labels.get(

                    code,

                    f"Code {code:g}"

                )

                records.append({

                    "Variable":
                    variable,

                    "Characteristic":
                    configuration[

                        "Display_Name"

                    ],

                    "Category_Code":
                    code,

                    "Category":
                    label,

                    "Cohort":
                    cohort_name,

                    "Count":
                    count,

                    "Denominator":
                    denominator,

                    "Percent":
                    count / denominator * 100.0

                })

            missing_count = int(

                values.isna().sum()

            )

            if missing_count > 0:

                records.append({

                    "Variable":
                    variable,

                    "Characteristic":
                    configuration[

                        "Display_Name"

                    ],

                    "Category_Code":
                    np.nan,

                    "Category":
                    "Missing",

                    "Cohort":
                    cohort_name,

                    "Count":
                    missing_count,

                    "Denominator":
                    denominator,

                    "Percent":
                    (
                        missing_count

                        /

                        denominator

                        *

                        100.0
                    )

                })

    return pd.DataFrame(

        records

    )


# ============================================================
# PUBLICATION TABLE I
# ============================================================

def create_publication_table(
    cohorts,
    categorical_summary
):

    records = []

    # --------------------------------------------------------
    # Cohort size
    # --------------------------------------------------------

    cohort_size_row = {

        "Characteristic":

        "Eligible participants, n",

        "Category":

        ""

    }

    for cohort_name, cohort in cohorts.items():

        cohort_size_row[cohort_name] = (

            f"{len(cohort):,}"

        )

    records.append(

        cohort_size_row

    )

    # --------------------------------------------------------
    # Target prevalence
    # --------------------------------------------------------

    target_row = {

        "Characteristic":

        "Cognitive function decline indicator",

        "Category":

        "Positive"

    }

    for cohort_name, cohort in cohorts.items():

        positive_count = int(

            cohort[TARGET].sum()

        )

        target_row[cohort_name] = (

            format_count_percent(

                positive_count,

                len(cohort)

            )

        )

    records.append(

        target_row

    )

    # --------------------------------------------------------
    # Continuous variables
    # --------------------------------------------------------

    continuous_configurations = [

        (
            "_AGE80",

            "Age, years",

            clean_age

        ),

        (
            "_BMI5",

            "Body mass index, kg/m²",

            clean_bmi

        ),

        (
            "PHYSHLTH",

            "Physically unhealthy days",

            clean_health_days

        ),

        (
            "MENTHLTH",

            "Mentally unhealthy days",

            clean_health_days

        )

    ]

    for variable, display_name, cleaner in (

        continuous_configurations

    ):

        mean_row = {

            "Characteristic":

            display_name,

            "Category":

            "Mean (SD)"

        }

        median_row = {

            "Characteristic":

            display_name,

            "Category":

            "Median [Q1, Q3]"

        }

        for cohort_name, cohort in cohorts.items():

            cleaned = cleaner(

                cohort[variable]

            )

            mean_row[cohort_name] = (

                format_mean_sd(

                    cleaned

                )

            )

            median_row[cohort_name] = (

                format_median_iqr(

                    cleaned

                )

            )

        records.append(

            mean_row

        )

        records.append(

            median_row

        )

    # --------------------------------------------------------
    # Categorical variables
    # --------------------------------------------------------

    publication_categorical_variables = [

        "SEXVAR",

        "_RACE",

        "EDUCA",

        "EMPLOY1",

        "GENHLTH",

        "_TOTINDA",

        "SMOKE100",

        "DIABETE4",

        "CHCKDNY2",

        "CVDCRHD4",

        "CVDSTRK3",

        "CHCCOPD3",

        "HAVARTH4"

    ]

    for variable in publication_categorical_variables:

        variable_data = categorical_summary[

            categorical_summary["Variable"]

            ==

            variable

        ].copy()

        if variable_data.empty:

            continue

        characteristic_name = (

            CATEGORICAL_VARIABLES[

                variable

            ][

                "Display_Name"

            ]

        )

        categories = (

            variable_data[

                [

                    "Category_Code",

                    "Category"

                ]

            ]
            .drop_duplicates()
            .sort_values(

                by="Category_Code",

                na_position="last"

            )

        )

        for _, category_row in categories.iterrows():

            category_name = category_row[

                "Category"

            ]

            publication_row = {

                "Characteristic":

                characteristic_name,

                "Category":

                category_name

            }

            for cohort_name in COHORT_ORDER:

                matching = variable_data[

                    (

                        variable_data["Cohort"]

                        ==

                        cohort_name

                    )

                    &

                    (

                        variable_data["Category"]

                        ==

                        category_name

                    )

                ]

                if matching.empty:

                    value = "0 (0.0%)"

                else:

                    count = int(

                        matching.iloc[0][

                            "Count"

                        ]

                    )

                    denominator = int(

                        matching.iloc[0][

                            "Denominator"

                        ]

                    )

                    value = format_count_percent(

                        count,

                        denominator

                    )

                publication_row[

                    cohort_name

                ] = value

            records.append(

                publication_row

            )

    publication_table = pd.DataFrame(

        records

    )

    return publication_table


# ============================================================
# MISSINGNESS AUDIT
# ============================================================

def create_missingness_report(cohorts):

    records = []

    for cohort_name, cohort in cohorts.items():

        for variable in FEATURES:

            missing_count = int(

                cohort[variable].isna().sum()

            )

            records.append({

                "Cohort":
                cohort_name,

                "Variable":
                variable,

                "Sample_Size":
                len(cohort),

                "Missing_Count":
                missing_count,

                "Missing_Percent":
                (
                    missing_count

                    /

                    len(cohort)

                    *

                    100.0
                )

            })

    return pd.DataFrame(

        records

    )


# ============================================================
# METADATA
# ============================================================

def create_metadata(
    cohorts
):

    return pd.DataFrame([

        {

            "Framework":

            "CogniGuard-ML",

            "Analysis":

            "Dataset Characteristics",

            "Development_Cohort":

            "BRFSS 2023",

            "Temporal_Validation_Cohort":

            "BRFSS 2024",

            "Development_Sample_Size":

            len(

                cohorts[

                    COHORT_ORDER[0]

                ]

            ),

            "Temporal_Validation_Sample_Size":

            len(

                cohorts[

                    COHORT_ORDER[1]

                ]

            ),

            "Target":

            TARGET,

            "Target_Positive_Original_Code":

            1,

            "Target_Negative_Original_Code":

            2,

            "Weighting_Method":

            "Unweighted descriptive statistics",

            "Model_Training_Performed":

            False,

            "Preprocessing_Fitted":

            False,

            "Threshold_Modified":

            False

        }

    ])


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(

        "COGNIGUARD-ML DATASET "
        "CHARACTERISTICS GENERATOR"

    )

    print("=" * 70)

    os.makedirs(

        OUTPUT_DIRECTORY,

        exist_ok=True

    )

    # ========================================================
    # LOAD DATA
    # ========================================================

    print(

        "\nLoading Merged Dataset..."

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

    print(

        "Merged Dataset Shape :",

        dataframe.shape

    )

    # ========================================================
    # CREATE COHORTS
    # ========================================================

    print(

        "\nCreating Eligible Temporal Cohorts..."

    )

    cohorts = create_cohorts(

        dataframe

    )

    for cohort_name, cohort in cohorts.items():

        print(

            f"{cohort_name:<35}: "
            f"{cohort.shape}"

        )

    # ========================================================
    # GENERATE REPORTS
    # ========================================================

    print(

        "\nGenerating Descriptive Reports..."

    )

    overall_summary = create_overall_summary(

        cohorts

    )

    continuous_summary = (

        create_continuous_summary(

            cohorts

        )

    )

    categorical_summary = (

        create_categorical_summary(

            cohorts

        )

    )

    publication_table = (

        create_publication_table(

            cohorts,

            categorical_summary

        )

    )

    missingness_report = (

        create_missingness_report(

            cohorts

        )

    )

    metadata = create_metadata(

        cohorts

    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    overall_summary.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "dataset_cohort_summary.csv"

        ),

        index=False

    )

    continuous_summary.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "dataset_continuous_characteristics.csv"

        ),

        index=False

    )

    categorical_summary.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "dataset_categorical_characteristics.csv"

        ),

        index=False

    )

    publication_table.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "table_0_dataset_characteristics.csv"

        ),

        index=False

    )

    missingness_report.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "dataset_characteristics_missingness.csv"

        ),

        index=False

    )

    metadata.to_csv(

        os.path.join(

            OUTPUT_DIRECTORY,

            "dataset_characteristics_metadata.csv"

        ),

        index=False

    )

    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================

    print("\n" + "=" * 70)

    print("COHORT SUMMARY")

    print("=" * 70)

    print(

        overall_summary.to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("CONTINUOUS CHARACTERISTICS")

    print("=" * 70)

    display_continuous_columns = [

        "Characteristic",

        "Cohort",

        "Valid_N",

        "Missing_N",

        "Mean",

        "Standard_Deviation",

        "Median",

        "Q1",

        "Q3"

    ]

    print(

        continuous_summary[

            display_continuous_columns

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("PUBLICATION TABLE I PREVIEW")

    print("=" * 70)

    print(

        publication_table.head(

            50

        ).to_string(

            index=False

        )

    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 70)

    print(

        "DATASET CHARACTERISTICS "
        "GENERATION COMPLETED SUCCESSFULLY"

    )

    print("=" * 70)

    print("\nSaved Files")

    print(

        "1. results/final_report/"
        "dataset_cohort_summary.csv"

    )

    print(

        "2. results/final_report/"
        "dataset_continuous_characteristics.csv"

    )

    print(

        "3. results/final_report/"
        "dataset_categorical_characteristics.csv"

    )

    print(

        "4. results/final_report/"
        "table_0_dataset_characteristics.csv"

    )

    print(

        "5. results/final_report/"
        "dataset_characteristics_missingness.csv"

    )

    print(

        "6. results/final_report/"
        "dataset_characteristics_metadata.csv"

    )

    print(

        "\nStatistics are unweighted descriptive summaries."

    )

    print(

        "No model was trained."

    )

    print(

        "No preprocessing component was fitted."

    )

    print(

        "No threshold was modified."

    )


if __name__ == "__main__":

    main()