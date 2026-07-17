"""
==========================================================
CogniGuard-ML

Leakage Detector

==========================================================
"""

from src.leakage.leakage_rules import (
    TARGET,
    SAFE_FEATURES,
    LEAKAGE_FEATURES,
    INVESTIGATE_FEATURES
)


class LeakageDetector:

    def __init__(self, dataframe):

        self.df = dataframe

    def report(self):

        print("\nLEAKAGE REPORT")

        print("=" * 60)

        print(f"Target : {TARGET}")

        print()

        print(
            f"Safe Features : {len(SAFE_FEATURES)}"
        )

        print(
            f"Investigate : {len(INVESTIGATE_FEATURES)}"
        )

        print(
            f"Leakage : {len(LEAKAGE_FEATURES)}"
        )