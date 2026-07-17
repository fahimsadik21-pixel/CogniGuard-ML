"""
==========================================================
CogniGuard-ML

Module:
Feature Inventory

Purpose:
Analyze and compare common features between
BRFSS 2023 and BRFSS 2024.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class FeatureInventory:

    def __init__(self, df_2023, df_2024):

        self.df23 = df_2023
        self.df24 = df_2024

    def generate_inventory(self):

        variables = sorted(
            list(
                set(self.df23.columns)
                &
                set(self.df24.columns)
            )
        )

        inventory = []

        for var in variables:

            inventory.append({

                "Variable": var,

                "Exists_2023": True,

                "Exists_2024": True,

                "Dtype_2023":
                    str(self.df23[var].dtype),

                "Dtype_2024":
                    str(self.df24[var].dtype),

                "Missing_2023(%)":
                    round(
                        self.df23[var].isna().mean()*100,
                        2
                    ),

                "Missing_2024(%)":
                    round(
                        self.df24[var].isna().mean()*100,
                        2
                    )

            })

        return pd.DataFrame(inventory)