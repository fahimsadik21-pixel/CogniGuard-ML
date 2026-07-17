"""
==========================================================
CogniGuard-ML

Baseline Model Comparison

Purpose:
Compare baseline model performance and rank models.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class ModelComparison:

    def __init__(self, filepath):

        self.filepath = filepath

    def compare(self):

        df = pd.read_csv(

            self.filepath

        )

        ranking = df.sort_values(

            by=[

                "ROC_AUC",

                "F1",

                "MCC"

            ],

            ascending=False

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

        return ranking

    def best_model(self):

        ranking = self.compare()

        return ranking.iloc[0]