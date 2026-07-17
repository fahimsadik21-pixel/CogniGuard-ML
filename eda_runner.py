"""
==========================================================
CogniGuard-ML

EDA Runner

Purpose:
Generate publication-quality EDA figures.

==========================================================
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main():

    print("=" * 60)
    print("EDA RUNNER")
    print("=" * 60)

    # ======================================================
    # Load Dataset
    # ======================================================

    df = pd.read_csv(
        "results/ml_dataset_imputed.csv"
    )

    os.makedirs(
        "results/figures",
        exist_ok=True
    )

    # ======================================================
    # Figure 1
    # Target Distribution
    # ======================================================

    counts = df["CIMEMLO1"].value_counts().sort_index()

    plt.figure(figsize=(6,5))

    plt.bar(
        ["No", "Yes"],
        counts.values
    )

    plt.title("Target Distribution")

    plt.xlabel("Cognitive Decline")

    plt.ylabel("Number of Participants")

    plt.tight_layout()

    plt.savefig(
        "results/figures/figure_1_target_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nFigure 1 Saved Successfully.")

    # ======================================================
    # Figure 2
    # Correlation Heatmap
    # ======================================================

    plt.figure(figsize=(12,10))

    corr = df.corr(numeric_only=True)

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        "results/figures/figure_2_correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("Figure 2 Saved Successfully.")


if __name__ == "__main__":
    main()