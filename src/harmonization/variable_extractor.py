"""
==========================================================
CogniGuard-ML

Module:
Variable Extractor

Purpose:
Extract variable names from BRFSS datasets.

==========================================================
"""

import pandas as pd


class VariableExtractor:

    def __init__(self, dataframe):
        self.df = dataframe

    def extract(self):

        variables = pd.DataFrame({

            "Variable": self.df.columns,

            "Data_Type": self.df.dtypes.astype(str)

        })

        return variables