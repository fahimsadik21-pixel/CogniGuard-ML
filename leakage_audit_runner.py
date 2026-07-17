"""
============================================================
CogniGuard-ML

Automated Leakage Audit Runner
============================================================
"""

from src.audit.leakage_detector import (
    LeakageResistanceAuditor
)


def main():

    print("=" * 70)

    print(
        "COGNIGUARD-ML AUTOMATED "
        "LEAKAGE-RESISTANCE AUDIT"
    )

    print("=" * 70)

    auditor = LeakageResistanceAuditor(

        project_root=".",

        target="CIMEMLO1",

        year_column="YEAR",

        development_year=2023,

        validation_year=2024

    )

    results = auditor.run_all()

    print("\n" + "=" * 70)

    print("DETAILED AUDIT RESULTS")

    print("=" * 70)

    display_columns = [

        "check_id",

        "category",

        "check_name",

        "status",

        "evidence"

    ]

    print(

        results[

            display_columns

        ].to_string(

            index=False

        )

    )

    summary = auditor.summary()

    print("\n" + "=" * 70)

    print("AUDIT SUMMARY")

    print("=" * 70)

    print(

        "Total Checks :",

        summary[

            "total_checks"

        ]

    )

    print(

        "PASS         :",

        summary[

            "pass_count"

        ]

    )

    print(

        "WARN         :",

        summary[

            "warn_count"

        ]

    )

    print(

        "FAIL         :",

        summary[

            "fail_count"

        ]

    )

    print(

        "Overall      :",

        summary[

            "overall_status"

        ]

    )

    saved_files = auditor.save_reports(

        "results/audit"

    )

    print("\n" + "=" * 70)

    print("LEAKAGE AUDIT COMPLETED")

    print("=" * 70)

    print("\nSaved Files")

    for label, path in (

        saved_files.items()

    ):

        print(

            f"{label:<16}: {path}"

        )

    if summary[

        "fail_count"

    ] > 0:

        raise SystemExit(

            "\nLeakage audit completed with "
            "FAIL results. Review:\n"
            "results/audit/"
            "leakage_audit_report.md"

        )


if __name__ == "__main__":

    main()