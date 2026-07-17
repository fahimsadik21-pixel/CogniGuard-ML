"""
==========================================================
CogniGuard-ML

Paper Table Runner

Purpose:
Generate publication-ready baseline comparison table.

Author:
SK Fahim Sadik
==========================================================
"""

from src.training.paper_table_generator import PaperTableGenerator


def main():

    print("=" * 60)
    print("PAPER TABLE GENERATOR")
    print("=" * 60)

    generator = PaperTableGenerator(

        "results/reports/baseline_results.csv"

    )

    table = generator.generate()

    print("\nBaseline Model Comparison\n")

    print(table)

    table.to_csv(

        "results/reports/paper_table_1.csv",

        index=False

    )

    print("\nPaper Table Saved Successfully.")

    print(

        "Location : results/reports/paper_table_1.csv"

    )


if __name__ == "__main__":

    main()