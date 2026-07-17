import pandas as pd

from config import DATASETS

from src.audit.dataset_checker import DatasetChecker
from src.audit.dataset_loader import DatasetLoader
from src.audit.dataset_audit import DatasetAudit
from src.audit.variable_explorer import VariableExplorer

from src.harmonization.variable_extractor import VariableExtractor

from src.target.target_selector import TargetSelector
from src.target.target_validator import TargetValidator

from src.preprocessing.dataset_merger import DatasetMerger
from src.preprocessing.feature_inventory import FeatureInventory

from src.leakage.leakage_detector import LeakageDetector


def main():

    # ==========================================================
    # Dataset Verification
    # ==========================================================

    checker = DatasetChecker()

    if not checker.verify():
        return

    # ==========================================================
    # Load 2024 Dataset
    # ==========================================================

    df = DatasetLoader.load_dataset(DATASETS[2024])

    # ==========================================================
    # Dataset Audit
    # ==========================================================

    audit = DatasetAudit(df)

    summary = audit.get_summary()

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key:<25}: {value}")

    print("\nTop 10 Missing Variables")
    print("-" * 60)

    missing = audit.get_missing_report()

    print(missing.head(10))

    # ==========================================================
    # Variable Explorer
    # ==========================================================

    explorer = VariableExplorer(df)

    profile = explorer.generate_profile()

    profile.to_csv(
        "results/reports/2024_variable_profile.csv",
        index=False
    )

    print("\nVariable profile generated successfully.")

    # ==========================================================
    # Variable Extraction
    # ==========================================================

    extractor = VariableExtractor(df)

    variables = extractor.extract()

    variables.to_csv(
        "results/reports/2024_variables.csv",
        index=False
    )

    print("Variable list extracted successfully.")

    # ==========================================================
    # Target Analysis
    # ==========================================================

    print("\n" + "=" * 60)
    print("TARGET ANALYSIS")
    print("=" * 60)

    TARGET = "CIMEMLO1"

    selector = TargetSelector(df, TARGET)

    if selector.verify_target():

        print(f"Target Variable Found : {TARGET}")

        distribution = selector.target_distribution()

        print(distribution)

        distribution.to_csv(
            "results/reports/target_distribution.csv",
            index=False
        )

        print("\nTarget distribution saved.")

    else:

        print("Target Variable NOT Found.")

    # ==========================================================
    # Multi-Year Target Validation
    # ==========================================================

    print("\n" + "=" * 60)
    print("MULTI-YEAR TARGET VALIDATION")
    print("=" * 60)

    results = []

    for year, path in DATASETS.items():

        print(f"Checking {year}...")

        temp_df = DatasetLoader.load_dataset(path)

        validator = TargetValidator(
            temp_df,
            year,
            TARGET
        )

        results.append(
            validator.validate()
        )

        del temp_df

    validation_report = pd.DataFrame(results)

    print(validation_report)

    validation_report.to_csv(
        "results/reports/multi_year_target_validation.csv",
        index=False
    )

    print("\nMulti-Year Target Validation Saved Successfully.")

    # ==========================================================
    # Load 2023 Dataset
    # ==========================================================

    print("\nLoading 2023 Dataset...")

    df2023 = DatasetLoader.load_dataset(DATASETS[2023])

    print("\nLoading 2024 Dataset...")

    df2024 = DatasetLoader.load_dataset(DATASETS[2024])

    # ==========================================================
    # Dataset Merger
    # ==========================================================

    merger = DatasetMerger(
        df2023,
        df2024
    )

    merged_df = merger.merge()

    merged_df.to_csv(
        "results/merged_dataset.csv",
        index=False
    )

    print("\nMerged Dataset Saved Successfully.")

    # ==========================================================
    # Feature Inventory
    # ==========================================================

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

    # ==========================================================
    # Leakage Detector
    # ==========================================================

    detector = LeakageDetector(
        merged_df
    )

    detector.report()


if __name__ == "__main__":
    main()