"""
==========================================================
CogniGuard-ML

Module:
Target Selector

Purpose:
Identify and analyze the target variable.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class TargetSelector:

    def __init__(self, dataframe, target_variable):
        self.df = dataframe
        self.target = target_variable

    def verify_target(self):

        return self.target in self.df.columns

    def target_distribution(self):

        distribution = (
            self.df[self.target]
            .value_counts(dropna=False)
            .reset_index()
        )

        distribution.columns = [
            "Response",
            "Count"
        ]

        distribution["Percentage"] = (
            distribution["Count"]
            / len(self.df)
            * 100
        ).round(2)

        return distribution