"""
==========================================================
CogniGuard-ML

Module:
Dataset Merger

Purpose:
Merge BRFSS 2023 and 2024 using common variables.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class DatasetMerger:

    def __init__(self, df2023, df2024):

        self.df23 = df2023
        self.df24 = df2024

    def merge(self):

        # Common columns
        common_columns = sorted(
            list(
                set(self.df23.columns).intersection(
                    set(self.df24.columns)
                )
            )
        )

        print("\nCommon Variables :", len(common_columns))

        # Keep only common columns
        df23 = self.df23[common_columns].copy()
        df24 = self.df24[common_columns].copy()

        # Add year column
        df23["YEAR"] = 2023
        df24["YEAR"] = 2024

        # Merge
        merged = pd.concat(
            [df23, df24],
            ignore_index=True
        )

        print("Merged Shape :", merged.shape)

        return merged