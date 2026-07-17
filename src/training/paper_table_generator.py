"""
==========================================================
CogniGuard-ML

Paper Table Generator

Purpose:
Generate publication-ready baseline model comparison table.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class PaperTableGenerator:

    def __init__(self, filepath):

        self.filepath = filepath

    def generate(self):

        df = pd.read_csv(self.filepath)

        columns = [

            "Model",
            "Accuracy",
            "Balanced_Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC",
            "MCC",
            "Cohen_Kappa",
            "Brier_Score"

        ]

        table = df[columns].copy()

        numeric_columns = table.columns[1:]

        table[numeric_columns] = table[numeric_columns].round(4)

        return table