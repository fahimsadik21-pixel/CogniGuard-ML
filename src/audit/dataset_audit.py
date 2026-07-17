"""
==========================================================
CogniGuard-ML

Module:
Dataset Audit

Purpose:
Generate a basic quality audit report for a loaded dataset.

Author:
SK Fahim Sadik
==========================================================
"""

import pandas as pd


class DatasetAudit:

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def get_summary(self) -> dict:
        """Return overall dataset summary."""

        summary = {
            "Rows": self.df.shape[0],
            "Columns": self.df.shape[1],
            "Memory (MB)": round(
                self.df.memory_usage(deep=True).sum() / (1024 ** 2), 2
            ),
            "Duplicate Rows": int(self.df.duplicated().sum()),
            "Numeric Columns": len(
                self.df.select_dtypes(include="number").columns
            ),
            "Categorical Columns": len(
                self.df.select_dtypes(exclude="number").columns
            ),
        }

        return summary

    def get_missing_report(self) -> pd.DataFrame:
        """Return missing value report."""

        report = pd.DataFrame({
            "Missing Count": self.df.isna().sum()
        })

        report["Missing %"] = (
            report["Missing Count"] / len(self.df) * 100
        ).round(2)

        report = report.sort_values(
            by="Missing %",
            ascending=False
        )

        return report