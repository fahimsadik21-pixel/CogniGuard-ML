"""
==========================================================
CogniGuard-ML

Module:
Target Validator

Purpose:
Validate target variable across multiple BRFSS datasets.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class TargetValidator:

    def __init__(self, dataframe, year, target):

        self.df = dataframe
        self.year = year
        self.target = target

    def validate(self):

        if self.target not in self.df.columns:

            return {
                "Year": self.year,
                "Exists": False
            }

        counts = self.df[self.target].value_counts(dropna=False)

        result = {
            "Year": self.year,
            "Exists": True,
            "Rows": len(self.df),
            "Missing": int(self.df[self.target].isna().sum()),
            "Missing_Percentage":
                round(
                    self.df[self.target].isna().mean() * 100,
                    2
                ),

            "Yes": int(counts.get(1, 0)),
            "No": int(counts.get(2, 0)),
            "Don't Know": int(counts.get(7, 0)),
            "Refused": int(counts.get(9, 0))
        }

        return result