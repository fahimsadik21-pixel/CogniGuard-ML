"""
==========================================================
CogniGuard-ML

Temporal Preprocessor

Purpose:
Create leakage-resistant development and temporal
validation cohorts using source-year provenance.

All preprocessing parameters are learned exclusively
from the 2023 development cohort.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder


class TemporalPreprocessor:

    def __init__(
        self,
        target,
        year_column,
        features,
        continuous_features,
        categorical_features,
        development_year=2023,
        validation_year=2024
    ):

        self.target = target

        self.year_column = year_column

        self.features = features

        self.continuous_features = continuous_features

        self.categorical_features = categorical_features

        self.development_year = development_year

        self.validation_year = validation_year

        self.continuous_fill_values = {}

        self.categorical_fill_values = {}

        self.encoder = None

        self.feature_names = None

    # ======================================================
    # Target Cleaning
    # ======================================================

    def _clean_target(self, dataframe):

        dataframe = dataframe[

            dataframe[self.target].isin([1, 2])

        ].copy()

        dataframe[self.target] = dataframe[

            self.target

        ].map({

            1: 1,

            2: 0

        })

        return dataframe

    # ======================================================
    # Temporal Partition
    # ======================================================

    def create_temporal_cohorts(self, dataframe):

        dataframe = self._clean_target(

            dataframe

        )

        required_columns = [

            *self.features,

            self.target,

            self.year_column

        ]

        missing_columns = [

            column

            for column in required_columns

            if column not in dataframe.columns

        ]

        if missing_columns:

            raise ValueError(

                "Missing required columns: "

                + ", ".join(missing_columns)

            )

        development = dataframe[

            dataframe[self.year_column]

            == self.development_year

        ].copy()

        validation = dataframe[

            dataframe[self.year_column]

            == self.validation_year

        ].copy()

        development = development[

            required_columns

        ]

        validation = validation[

            required_columns

        ]

        return development, validation

    # ======================================================
    # Fit Missing Value Parameters
    # ======================================================

    def _fit_imputation(self, development):

        for feature in self.continuous_features:

            self.continuous_fill_values[feature] = (

                development[feature].median()

            )

        for feature in self.categorical_features:

            mode = development[feature].mode(

                dropna=True

            )

            if mode.empty:

                raise ValueError(

                    f"No valid mode found for {feature}"

                )

            self.categorical_fill_values[feature] = (

                mode.iloc[0]

            )

    # ======================================================
    # Apply Missing Value Parameters
    # ======================================================

    def _apply_imputation(self, dataframe):

        dataframe = dataframe.copy()

        for feature, fill_value in (

            self.continuous_fill_values.items()

        ):

            dataframe[feature] = dataframe[

                feature

            ].fillna(

                fill_value

            )

        for feature, fill_value in (

            self.categorical_fill_values.items()

        ):

            dataframe[feature] = dataframe[

                feature

            ].fillna(

                fill_value

            )

        return dataframe

    # ======================================================
    # Fit Preprocessor
    # ======================================================

    def fit(self, development):

        self._fit_imputation(

            development

        )

        development_imputed = self._apply_imputation(

            development

        )

        self.encoder = OneHotEncoder(

            handle_unknown="ignore",

            sparse_output=False,

            dtype=np.float32

        )

        self.encoder.fit(

            development_imputed[

                self.categorical_features

            ]

        )

        encoded_names = (

            self.encoder.get_feature_names_out(

                self.categorical_features

            ).tolist()

        )

        self.feature_names = [

            *self.continuous_features,

            *encoded_names

        ]

        return self

    # ======================================================
    # Transform Cohort
    # ======================================================

    def transform(self, dataframe):

        if self.encoder is None:

            raise RuntimeError(

                "TemporalPreprocessor has not been fitted."

            )

        dataframe = self._apply_imputation(

            dataframe

        )

        continuous_dataframe = (

            dataframe[

                self.continuous_features

            ]

            .astype(np.float32)

            .reset_index(drop=True)

        )

        encoded_array = self.encoder.transform(

            dataframe[

                self.categorical_features

            ]

        )

        encoded_names = (

            self.encoder.get_feature_names_out(

                self.categorical_features

            )

        )

        encoded_dataframe = pd.DataFrame(

            encoded_array,

            columns=encoded_names

        )

        X = pd.concat(

            [

                continuous_dataframe,

                encoded_dataframe

            ],

            axis=1

        )

        X = X[

            self.feature_names

        ]

        y = dataframe[

            self.target

        ].astype(int).reset_index(

            drop=True

        )

        return X, y

    # ======================================================
    # Fit and Transform Development
    # ======================================================

    def fit_transform(self, development):

        self.fit(

            development

        )

        return self.transform(

            development

        )