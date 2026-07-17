"""
==========================================================
CogniGuard-ML

Module:
Dataset Checker

Purpose:
Verify whether all required BRFSS datasets exist
before any processing starts.

Author:
SK Fahim Sadik
==========================================================
"""

from pathlib import Path
from config import DATASETS


class DatasetChecker:

    def __init__(self):
        self.datasets = DATASETS

    def verify(self):

        print("\n" + "=" * 60)
        print("DATASET VERIFICATION")
        print("=" * 60)

        all_ok = True

        for year, path in self.datasets.items():

            if Path(path).exists():

                size_mb = Path(path).stat().st_size / (1024 * 1024)

                print(f"[PASS] {year} : {path.name} ({size_mb:.2f} MB)")

            else:

                print(f"[FAIL] {year} : File Not Found")

                all_ok = False

        print("=" * 60)

        return all_ok