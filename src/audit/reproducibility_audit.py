"""
============================================================
CogniGuard-ML

Reproducibility and Experiment Audit
============================================================

Purpose:
Create a reproducibility manifest containing:

- Python version
- Operating system information
- package versions
- random seed configuration
- dataset hashes
- model and artifact hashes
- file sizes
- execution timestamp
- project structure audit

This module performs reporting only.
============================================================
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys

from datetime import datetime
from pathlib import Path

import pandas as pd


class ReproducibilityAuditor:

    def __init__(
        self,
        project_root=".",
        random_state=42
    ):

        self.project_root = Path(

            project_root

        ).resolve()

        self.random_state = int(

            random_state

        )

        self.output_directory = (

            self.project_root

            / "results"

            / "reproducibility"

        )

        self.artifact_paths = {

            "Merged Dataset":
            "results/merged_dataset.csv",

            "Temporal Preprocessing Audit":
            (
                "results/reports/"
                "temporal_preprocessing_audit.csv"
            ),

            "Temporal CV Results":
            (
                "results/reports/"
                "temporal_cv_baseline_results.csv"
            ),

            "Optimization Parameters":
            (
                "results/reports/"
                "temporal_best_lightgbm_parameters.csv"
            ),

            "Threshold Report":
            (
                "results/reports/"
                "selected_threshold.csv"
            ),

            "Locked Threshold":
            (
                "results/models/"
                "locked_threshold.pkl"
            ),

            "Optimized Pipeline":
            (
                "results/models/"
                "temporal_optimized_lightgbm_pipeline.pkl"
            ),

            "OOF Predictions":
            (
                "results/predictions/"
                "temporal_lightgbm_oof_predictions.csv"
            ),

            "Temporal Predictions":
            (
                "results/predictions/"
                "brfss_2024_temporal_predictions.csv"
            ),

            "Calibration Artifact":
            (
                "results/models/"
                "development_sigmoid_calibrator.pkl"
            ),

            "Calibration Report":
            (
                "results/reports/"
                "development_calibration_comparison.csv"
            ),

            "SHAP Importance":
            (
                "results/explainability/"
                "grouped_original_feature_shap_importance.csv"
            ),

            "SHAP Metadata":
            (
                "results/explainability/"
                "shap_analysis_metadata.csv"
            ),

            "Subgroup Results":
            (
                "results/subgroup/"
                "subgroup_performance_results.csv"
            ),

            "Subgroup Confidence Intervals":
            (
                "results/subgroup/"
                "subgroup_bootstrap_confidence_intervals.csv"
            ),

            "Leakage Audit Summary":
            (
                "results/audit/"
                "leakage_audit_summary.csv"
            ),

            "Final Framework Summary":
            (
                "results/final_report/"
                "cogniguard_framework_summary.csv"
            )

        }

        self.package_names = [

            "numpy",

            "pandas",

            "scipy",

            "scikit-learn",

            "lightgbm",

            "xgboost",

            "catboost",

            "optuna",

            "shap",

            "joblib",

            "matplotlib"

        ]

    # ========================================================
    # FILE HASH
    # ========================================================

    @staticmethod
    def calculate_sha256(
        file_path,
        chunk_size=1024 * 1024
    ):

        digest = hashlib.sha256()

        with open(

            file_path,

            "rb"

        ) as file_handle:

            while True:

                chunk = file_handle.read(

                    chunk_size

                )

                if not chunk:

                    break

                digest.update(

                    chunk

                )

        return digest.hexdigest()

    # ========================================================
    # PACKAGE VERSIONS
    # ========================================================

    def collect_package_versions(self):

        records = []

        for package_name in self.package_names:

            try:

                package_version = (

                    importlib.metadata.version(

                        package_name

                    )

                )

                installed = True

            except (

                importlib.metadata.PackageNotFoundError

            ):

                package_version = None

                installed = False

            records.append({

                "Package":
                package_name,

                "Installed":
                installed,

                "Version":
                package_version

            })

        return pd.DataFrame(

            records

        )

    # ========================================================
    # SYSTEM INFORMATION
    # ========================================================

    def collect_system_information(self):

        information = {

            "Audit_Timestamp_UTC":
            datetime.utcnow().isoformat(

                timespec="seconds"

            ) + "Z",

            "Project_Root":
            str(

                self.project_root

            ),

            "Python_Version":
            sys.version.replace(

                "\n",

                " "

            ),

            "Python_Executable":
            sys.executable,

            "Operating_System":
            platform.system(),

            "Operating_System_Release":
            platform.release(),

            "Operating_System_Version":
            platform.version(),

            "Machine":
            platform.machine(),

            "Processor":
            platform.processor(),

            "Platform":
            platform.platform(),

            "Logical_CPU_Count":
            os.cpu_count(),

            "Random_State":
            self.random_state,

            "Development_Cohort":
            "BRFSS 2023",

            "Temporal_Validation_Cohort":
            "BRFSS 2024",

            "Framework":
            "CogniGuard-ML"

        }

        return pd.DataFrame([

            information

        ])

    # ========================================================
    # ARTIFACT MANIFEST
    # ========================================================

    def collect_artifact_manifest(self):

        records = []

        for artifact_name, relative_path in (

            self.artifact_paths.items()

        ):

            absolute_path = (

                self.project_root

                / relative_path

            )

            exists = absolute_path.exists()

            if exists:

                file_size_bytes = (

                    absolute_path.stat().st_size

                )

                modified_timestamp = (

                    datetime.fromtimestamp(

                        absolute_path.stat().st_mtime

                    ).isoformat(

                        timespec="seconds"

                    )

                )

                sha256 = self.calculate_sha256(

                    absolute_path

                )

            else:

                file_size_bytes = None

                modified_timestamp = None

                sha256 = None

            records.append({

                "Artifact":
                artifact_name,

                "Relative_Path":
                relative_path,

                "Exists":
                exists,

                "File_Size_Bytes":
                file_size_bytes,

                "Last_Modified_Local":
                modified_timestamp,

                "SHA256":
                sha256

            })

        return pd.DataFrame(

            records

        )

    # ========================================================
    # RANDOM STATE MANIFEST
    # ========================================================

    def collect_random_state_manifest(self):

        records = [

            {

                "Component":
                "Temporal CV",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "AutoML Ranking",

                "Random_State":
                "Inherited from CV",

                "Status":
                "Deterministic ranking"

            },

            {

                "Component":
                "Optuna Sampler",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "LightGBM",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "OOF Threshold Optimization",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "Calibration Cross-Fitting",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "TreeSHAP Sampling",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            },

            {

                "Component":
                "Subgroup Bootstrap",

                "Random_State":
                self.random_state,

                "Status":
                "Configured"

            }

        ]

        return pd.DataFrame(

            records

        )

    # ========================================================
    # REPRODUCIBILITY STATUS
    # ========================================================

    @staticmethod
    def calculate_status(
        artifact_manifest,
        package_versions
    ):

        missing_artifacts = artifact_manifest[

            artifact_manifest["Exists"]

            ==

            False

        ]

        missing_packages = package_versions[

            package_versions["Installed"]

            ==

            False

        ]

        if len(missing_artifacts) > 0:

            overall_status = (

                "INCOMPLETE_ARTIFACT_MANIFEST"

            )

        elif len(missing_packages) > 0:

            overall_status = (

                "COMPLETE_WITH_MISSING_OPTIONAL_PACKAGES"

            )

        else:

            overall_status = "REPRODUCIBILITY_READY"

        return {

            "Artifact_Count":
            len(artifact_manifest),

            "Existing_Artifact_Count":
            int(

                artifact_manifest[

                    "Exists"

                ].sum()

            ),

            "Missing_Artifact_Count":
            len(missing_artifacts),

            "Package_Count":
            len(package_versions),

            "Installed_Package_Count":
            int(

                package_versions[

                    "Installed"

                ].sum()

            ),

            "Missing_Package_Count":
            len(missing_packages),

            "Overall_Status":
            overall_status

        }

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    def run(self):

        self.output_directory.mkdir(

            parents=True,

            exist_ok=True

        )

        system_information = (

            self.collect_system_information()

        )

        package_versions = (

            self.collect_package_versions()

        )

        artifact_manifest = (

            self.collect_artifact_manifest()

        )

        random_state_manifest = (

            self.collect_random_state_manifest()

        )

        status = self.calculate_status(

            artifact_manifest,

            package_versions

        )

        status_dataframe = pd.DataFrame([

            status

        ])

        system_path = (

            self.output_directory

            / "system_information.csv"

        )

        package_path = (

            self.output_directory

            / "package_versions.csv"

        )

        artifact_path = (

            self.output_directory

            / "artifact_hash_manifest.csv"

        )

        random_state_path = (

            self.output_directory

            / "random_state_manifest.csv"

        )

        status_path = (

            self.output_directory

            / "reproducibility_status.csv"

        )

        json_path = (

            self.output_directory

            / "reproducibility_manifest.json"

        )

        system_information.to_csv(

            system_path,

            index=False

        )

        package_versions.to_csv(

            package_path,

            index=False

        )

        artifact_manifest.to_csv(

            artifact_path,

            index=False

        )

        random_state_manifest.to_csv(

            random_state_path,

            index=False

        )

        status_dataframe.to_csv(

            status_path,

            index=False

        )

        json_payload = {

            "system_information":
            system_information.iloc[0].to_dict(),

            "package_versions":
            package_versions.to_dict(

                orient="records"

            ),

            "artifact_manifest":
            artifact_manifest.to_dict(

                orient="records"

            ),

            "random_state_manifest":
            random_state_manifest.to_dict(

                orient="records"

            ),

            "reproducibility_status":
            status

        }

        json_path.write_text(

            json.dumps(

                json_payload,

                indent=2,

                default=str

            ),

            encoding="utf-8"

        )

        return {

            "system_information":
            system_information,

            "package_versions":
            package_versions,

            "artifact_manifest":
            artifact_manifest,

            "random_state_manifest":
            random_state_manifest,

            "status":
            status_dataframe,

            "saved_files": {

                "System Information":
                system_path,

                "Package Versions":
                package_path,

                "Artifact Hash Manifest":
                artifact_path,

                "Random State Manifest":
                random_state_path,

                "Reproducibility Status":
                status_path,

                "JSON Manifest":
                json_path

            }

        }