"""
============================================================
CogniGuard-ML

Reproducibility and Experiment Audit Runner
============================================================
"""

from src.audit.reproducibility_audit import (
    ReproducibilityAuditor
)


def main():

    print("=" * 70)

    print(
        "COGNIGUARD-ML REPRODUCIBILITY "
        "AND EXPERIMENT AUDIT"
    )

    print("=" * 70)

    auditor = ReproducibilityAuditor(

        project_root=".",

        random_state=42

    )

    results = auditor.run()

    print("\n" + "=" * 70)

    print("SYSTEM INFORMATION")

    print("=" * 70)

    print(

        results[

            "system_information"

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("PACKAGE VERSIONS")

    print("=" * 70)

    print(

        results[

            "package_versions"

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("ARTIFACT HASH MANIFEST")

    print("=" * 70)

    artifact_display_columns = [

        "Artifact",

        "Exists",

        "File_Size_Bytes",

        "SHA256"

    ]

    print(

        results[

            "artifact_manifest"

        ][

            artifact_display_columns

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("RANDOM STATE MANIFEST")

    print("=" * 70)

    print(

        results[

            "random_state_manifest"

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print("REPRODUCIBILITY STATUS")

    print("=" * 70)

    print(

        results[

            "status"

        ].to_string(

            index=False

        )

    )

    print("\n" + "=" * 70)

    print(
        "REPRODUCIBILITY AUDIT "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 70)

    print("\nSaved Files")

    for label, path in results[

        "saved_files"

    ].items():

        print(

            f"{label:<25}: {path}"

        )


if __name__ == "__main__":

    main()