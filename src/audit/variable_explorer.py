"""
==========================================================
CogniGuard-ML

Module:
Variable Explorer

Purpose:
Generate a variable profile for the dataset.
==========================================================
"""

import pandas as pd


class VariableExplorer:

    def __init__(self, dataframe):
        self.df = dataframe

    def generate_profile(self):

        profile = pd.DataFrame({
            "Variable": self.df.columns,
            "Data_Type": self.df.dtypes.astype(str),
            "Missing_Count": self.df.isna().sum().values,
            "Missing_Percentage": (
                self.df.isna().mean() * 100
            ).round(2).values,
            "Unique_Values": self.df.nunique(dropna=True).values
        })

        profile = profile.sort_values(
            by="Missing_Percentage",
            ascending=False
        )

        return profile