"""
==========================================================
CogniGuard-ML

Cross-Validated AutoML Model Selector

Purpose:
Automatically rank and select candidate models using
development-only cross-validation results.

Selection Policy:
1. F1-score
2. Matthews Correlation Coefficient
3. ROC-AUC
4. Recall

No held-out test-set metric is used for model selection.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class AutoMLSelector:

    def __init__(self, filepath):

        self.filepath = filepath

        self.selection_metrics = [

            "F1",

            "MCC",

            "ROC_AUC",

            "Recall"

        ]

    # ======================================================
    # Validate Input
    # ======================================================

    def _validate(self, dataframe):

        required_columns = [

            "Model",

            *self.selection_metrics

        ]

        missing_columns = [

            column

            for column in required_columns

            if column not in dataframe.columns

        ]

        if missing_columns:

            raise ValueError(

                "Missing required AutoML columns: "

                + ", ".join(missing_columns)

            )

    # ======================================================
    # Rank Candidate Models
    # ======================================================

    def select(self):

        dataframe = pd.read_csv(

            self.filepath

        )

        self._validate(

            dataframe

        )

        ranking = dataframe.sort_values(

            by=self.selection_metrics,

            ascending=[

                False,

                False,

                False,

                False

            ]

        ).reset_index(

            drop=True

        )

        ranking.insert(

            0,

            "Rank",

            range(

                1,

                len(ranking) + 1

            )

        )

        ranking["Selection_Policy"] = (

            "F1 > MCC > ROC_AUC > Recall"

        )

        return ranking

    # ======================================================
    # Select Best Model
    # ======================================================

    def get_best_model(self):

        ranking = self.select()

        return ranking.iloc[[0]].copy()