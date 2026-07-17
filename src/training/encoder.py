"""
==========================================================
CogniGuard-ML

Dataset Encoder

Purpose:
Create encoded dataset for linear models.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class DatasetEncoder:

    def __init__(self, dataframe):

        self.df = dataframe.copy()

    def encode(self):

        encoded_df = pd.get_dummies(

            self.df,

            columns=[

                "_RACE",

                "MARITAL"

            ],

            drop_first=True

        )

        print("\nEncoded Shape :", encoded_df.shape)

        return encoded_df