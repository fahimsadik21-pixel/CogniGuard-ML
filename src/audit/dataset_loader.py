"""
==========================================================
CogniGuard-ML

Module:
Dataset Loader

Purpose:
Load a single BRFSS dataset safely.

==========================================================
"""

import pandas as pd
from pathlib import Path


class DatasetLoader:

    @staticmethod
    def load_dataset(file_path):

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"{file_path} not found.")

        print(f"\nLoading {file_path.name} ...")

        df = pd.read_sas(file_path)

        print("Loaded Successfully.")

        return df