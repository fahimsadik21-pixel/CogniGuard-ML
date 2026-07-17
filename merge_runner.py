"""
==========================================================
CogniGuard-ML

Merge Runner

Purpose:
1. Load BRFSS 2023 & 2024
2. Generate Feature Inventory
3. Merge Dataset

Author:
SK Fahim Sadik
==========================================================
"""

from config import DATASETS

from src.audit.dataset_checker import DatasetChecker
from src.audit.dataset_loader import DatasetLoader

from src.preprocessing.feature_inventory import FeatureInventory
from src.preprocessing.dataset_merger import DatasetMerger


def main():

    print("=" * 60)
    print("MERGE RUNNER")
    print("=" * 60)

    checker = DatasetChecker()

    if not checker.verify():
        return

    # ------------------------------------------------------
    # Load Datasets
    # ------------------------------------------------------

    print("\nLoading BRFSS 2023...")

    df2023 = DatasetLoader.load_dataset(
        DATASETS[2023]
    )

    print("\nLoading BRFSS 2024...")

    df2024 = DatasetLoader.load_dataset(
        DATASETS[2024]
    )

    # ------------------------------------------------------
    # Feature Inventory
    # ------------------------------------------------------

    print("\nGenerating Feature Inventory...")

    inventory = FeatureInventory(
        df2023,
        df2024
    )

    feature_report = inventory.generate_inventory()

    feature_report.to_csv(
        "results/reports/feature_inventory.csv",
        index=False
    )

    print("Feature Inventory Saved Successfully.")

    # ------------------------------------------------------
    # Dataset Merge
    # ------------------------------------------------------

    merger = DatasetMerger(
        df2023,
        df2024
    )

    merged = merger.merge()

    print("\nSaving merged dataset...")

    merged.to_csv(
        "results/merged_dataset.csv",
        index=False
    )

    print("\nMerged Dataset Saved Successfully.")

    print("\nFinal Shape :", merged.shape)


if __name__ == "__main__":
    main()