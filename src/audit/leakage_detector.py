"""
============================================================
CogniGuard-ML

Automated Leakage-Resistance Auditor
============================================================

This module audits saved CogniGuard-ML artifacts.

It does not:
- train models
- refit preprocessing
- modify thresholds
- regenerate predictions
============================================================
"""

from __future__ import annotations

import hashlib
import json

from dataclasses import asdict
from dataclasses import dataclass

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


@dataclass
class AuditResult:

    check_id: str

    category: str

    check_name: str

    status: str

    evidence: str

    recommendation: str = ""


class LeakageResistanceAuditor:

    VALID_STATUSES = {

        "PASS",

        "WARN",

        "FAIL"

    }

    FEATURES = [

        "_AGE80",

        "SEXVAR",

        "_RACE",

        "MARITAL",

        "EDUCA",

        "INCOME3",

        "EMPLOY1",

        "_BMI5",

        "SMOKE100",

        "ALCDAY4",

        "_TOTINDA",

        "GENHLTH",

        "PHYSHLTH",

        "MENTHLTH",

        "DIABETE4",

        "CHCKDNY2",

        "CVDCRHD4",

        "CVDSTRK3",

        "CHCCOPD3",

        "HAVARTH4"

    ]

    def __init__(
        self,
        project_root=".",
        target="CIMEMLO1",
        year_column="YEAR",
        development_year=2023,
        validation_year=2024
    ):

        self.project_root = Path(

            project_root

        ).resolve()

        self.target = target

        self.year_column = year_column

        self.development_year = development_year

        self.validation_year = validation_year

        self.results = []

        results_directory = (

            self.project_root

            / "results"

        )

        self.paths = {

            "merged_dataset":

            results_directory
            / "merged_dataset.csv",

            "preprocessing_audit":

            results_directory
            / "reports"
            / "temporal_preprocessing_audit.csv",

            "cv_results":

            results_directory
            / "reports"
            / "temporal_cv_baseline_results.csv",

            "optimization_report":

            results_directory
            / "reports"
            / "temporal_best_lightgbm_parameters.csv",

            "threshold_report":

            results_directory
            / "reports"
            / "selected_threshold.csv",

            "threshold_artifact":

            results_directory
            / "models"
            / "locked_threshold.pkl",

            "calibration_artifact":

            results_directory
            / "models"
            / "development_sigmoid_calibrator.pkl",

            "shap_metadata":

            results_directory
            / "explainability"
            / "shap_analysis_metadata.csv",

            "temporal_validation":

            results_directory
            / "reports"
            / "temporal_validation_results.csv",

            "subgroup_metadata":

            results_directory
            / "subgroup"
            / "subgroup_audit_metadata.csv",

            "subgroup_uncertainty":

            results_directory
            / "subgroup"
            / "subgroup_uncertainty_metadata.csv",

            "optimized_pipeline":

            results_directory
            / "models"
            / "temporal_optimized_lightgbm_pipeline.pkl",

            "oof_predictions":

            results_directory
            / "predictions"
            / "temporal_lightgbm_oof_predictions.csv",

            "temporal_predictions":

            results_directory
            / "predictions"
            / "brfss_2024_temporal_predictions.csv"

        }

    # ========================================================
    # HELPERS
    # ========================================================

    @staticmethod
    def _truthy(value):

        if isinstance(

            value,

            (bool, np.bool_)

        ):

            return bool(value)

        if value is None:

            return False

        if pd.isna(value):

            return False

        if isinstance(

            value,

            (
                int,
                float,
                np.integer,
                np.floating
            )

        ):

            return bool(value)

        return str(

            value

        ).strip().lower() in {

            "true",

            "1",

            "yes",

            "y",

            "pass",

            "completed"

        }

    @staticmethod
    def _text(value):

        if value is None:

            return ""

        if pd.isna(value):

            return ""

        return str(

            value

        ).strip().lower()

    @staticmethod
    def _read_csv(path):

        path = Path(path)

        if not path.exists():

            raise FileNotFoundError(

                f"Required file not found: {path}"

            )

        return pd.read_csv(path)

    @staticmethod
    def _find_column(
        dataframe,
        candidates
    ):

        column_map = {

            str(column).strip().lower():

            column

            for column in dataframe.columns

        }

        for candidate in candidates:

            key = str(

                candidate

            ).strip().lower()

            if key in column_map:

                return column_map[key]

        return None

    def _first(
        self,
        dataframe,
        candidates
    ):

        column = self._find_column(

            dataframe,

            candidates

        )

        if column is None:

            return None

        if dataframe.empty:

            return None

        return dataframe.iloc[0][column]

    @staticmethod
    def _sha256(path):

        digest = hashlib.sha256()

        with open(

            path,

            "rb"

        ) as file_handle:

            while True:

                chunk = file_handle.read(

                    1024 * 1024

                )

                if not chunk:

                    break

                digest.update(chunk)

        return digest.hexdigest()

    def _add(
        self,
        check_id,
        category,
        check_name,
        status,
        evidence,
        recommendation=""
    ):

        status = str(

            status

        ).strip().upper()

        if status not in self.VALID_STATUSES:

            raise ValueError(

                f"Invalid audit status: {status}"

            )

        self.results.append(

            AuditResult(

                check_id=check_id,

                category=category,

                check_name=check_name,

                status=status,

                evidence=str(evidence),

                recommendation=str(

                    recommendation

                )

            )

        )

    # ========================================================
    # ARTIFACT AUDIT
    # ========================================================

    def audit_required_artifacts(self):

        missing = [

            name

            for name, path in self.paths.items()

            if not path.exists()

        ]

        self._add(

            check_id="A01",

            category="Artifact Integrity",

            check_name=(
                "Required experimental artifacts exist"
            ),

            status=(

                "PASS"

                if not missing

                else "FAIL"

            ),

            evidence=(

                "All required artifacts were found."

                if not missing

                else f"Missing artifacts: {missing}"

            ),

            recommendation=(

                ""

                if not missing

                else (
                    "Generate missing artifacts "
                    "before final reporting."
                )

            )

        )

    # ========================================================
    # FEATURE LEAKAGE
    # ========================================================

    def audit_feature_leakage(self):

        target_excluded = (

            self.target

            not in

            self.FEATURES

        )

        year_excluded = (

            self.year_column

            not in

            self.FEATURES

        )

        self._add(

            check_id="A02",

            category="Feature Leakage",

            check_name=(
                "Target excluded from predictors"
            ),

            status=(

                "PASS"

                if target_excluded

                else "FAIL"

            ),

            evidence=(

                f"Target={self.target}; "
                f"predictor count={len(self.FEATURES)}."

            )

        )

        self._add(

            check_id="A03",

            category="Feature Leakage",

            check_name=(
                "YEAR excluded from predictors"
            ),

            status=(

                "PASS"

                if year_excluded

                else "FAIL"

            ),

            evidence=(

                f"Temporal column={self.year_column}."

            )

        )

    # ========================================================
    # TEMPORAL SEPARATION
    # ========================================================

    def audit_temporal_separation(self):

        dataframe = pd.read_csv(

            self.paths[

                "merged_dataset"

            ],

            usecols=[

                self.year_column,

                self.target

            ]

        )

        dataframe = dataframe[

            dataframe[

                self.target

            ].isin([1, 2])

        ]

        years = pd.to_numeric(

            dataframe[

                self.year_column

            ],

            errors="coerce"

        )

        development_count = int(

            (

                years

                ==

                self.development_year

            ).sum()

        )

        validation_count = int(

            (

                years

                ==

                self.validation_year

            ).sum()

        )

        passed = (

            self.development_year

            <

            self.validation_year

            and

            development_count > 0

            and

            validation_count > 0

        )

        self._add(

            check_id="A04",

            category="Temporal Leakage",

            check_name=(
                "Development precedes validation"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Development={self.development_year}, "
                f"n={development_count}; "

                f"validation={self.validation_year}, "
                f"n={validation_count}."

            )

        )

    # ========================================================
    # DATASET OVERLAP
    # ========================================================

    def audit_signature_overlap(self):

        use_columns = [

            *self.FEATURES,

            self.target,

            self.year_column

        ]

        dataframe = pd.read_csv(

            self.paths[

                "merged_dataset"

            ],

            usecols=use_columns

        )

        dataframe = dataframe[

            dataframe[

                self.target

            ].isin([1, 2])

        ].copy()

        years = pd.to_numeric(

            dataframe[

                self.year_column

            ],

            errors="coerce"

        )

        signature_columns = [

            *self.FEATURES,

            self.target

        ]

        development = dataframe.loc[

            years

            ==

            self.development_year,

            signature_columns

        ]

        validation = dataframe.loc[

            years

            ==

            self.validation_year,

            signature_columns

        ]

        development_hashes = set(

            pd.util.hash_pandas_object(

                development,

                index=False

            ).tolist()

        )

        validation_hashes = (

            pd.util.hash_pandas_object(

                validation,

                index=False

            )

        )

        overlap_count = int(

            validation_hashes.isin(

                development_hashes

            ).sum()

        )

        status = (

            "PASS"

            if overlap_count == 0

            else "WARN"

        )

        self._add(

            check_id="A05",

            category="Dataset Overlap",

            check_name=(
                "Exact feature-target signature overlap"
            ),

            status=status,

            evidence=(

                f"Development rows={len(development)}; "

                f"validation rows={len(validation)}; "

                f"exact matching signatures="
                f"{overlap_count}."

            ),

            recommendation=(

                ""

                if overlap_count == 0

                else (
                    "Exact survey signatures do not "
                    "prove participant overlap. "
                    "A stable respondent identifier "
                    "is required for definitive checking."
                )

            )

        )

    # ========================================================
    # PREPROCESSING AUDIT
    # ========================================================

    def audit_preprocessing(self):

        dataframe = self._read_csv(

            self.paths[

                "preprocessing_audit"

            ]

        )

        fit_cohort = self._first(

            dataframe,

            [

                "Preprocessing_Fit_Cohort"

            ]

        )

        development_year = self._first(

            dataframe,

            [

                "Development_Year"

            ]

        )

        validation_year = self._first(

            dataframe,

            [

                "Temporal_Validation_Year"

            ]

        )

        feature_alignment = self._first(

            dataframe,

            [

                "Feature_Alignment"

            ]

        )

        passed = (

            str(

                self.development_year

            )

            in

            self._text(

                fit_cohort

            )

            and

            int(

                float(

                    development_year

                )

            )

            ==

            self.development_year

            and

            int(

                float(

                    validation_year

                )

            )

            ==

            self.validation_year

            and

            self._truthy(

                feature_alignment

            )

        )

        self._add(

            check_id="A06",

            category="Preprocessing Leakage",

            check_name=(
                "Preprocessing fitted on "
                "development cohort only"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Fit cohort={fit_cohort}; "

                f"development year="
                f"{development_year}; "

                f"validation year="
                f"{validation_year}; "

                f"feature alignment="
                f"{feature_alignment}."

            )

        )

    # ========================================================
    # CROSS-VALIDATION AUDIT
    # ========================================================

    def audit_cross_validation(self):

        dataframe = self._read_csv(

            self.paths[

                "cv_results"

            ]

        )

        preprocessing_values = {

            self._text(

                value

            )

            for value in dataframe[

                "Preprocessing"

            ].dropna()

        }

        fold_values = sorted(

            pd.to_numeric(

                dataframe[

                    "CV_Folds"

                ],

                errors="coerce"

            )
            .dropna()
            .unique()
            .tolist()

        )

        passed = (

            preprocessing_values

            ==

            {

                "fold-isolated"

            }

            and

            fold_values

            ==

            [5]

        )

        self._add(

            check_id="A07",

            category="Model Selection Leakage",

            check_name=(
                "CV preprocessing is fold-isolated"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Preprocessing="
                f"{sorted(preprocessing_values)}; "

                f"folds={fold_values}."

            )

        )

    # ========================================================
    # AUTOML AUDIT
    # ========================================================

    def audit_automl(self):

        dataframe = self._read_csv(

            self.paths[

                "cv_results"

            ]

        )

        required_columns = [

            "Model",

            "F1",

            "MCC",

            "ROC_AUC",

            "Recall"

        ]

        missing_columns = [

            column

            for column in required_columns

            if column not in dataframe.columns

        ]

        if missing_columns:

            self._add(

                check_id="A08",

                category="Model Selection Leakage",

                check_name=(
                    "AutoML selection uses "
                    "development CV"
                ),

                status="FAIL",

                evidence=(

                    f"Missing columns="
                    f"{missing_columns}."

                )

            )

            return

        selected_model = (

            dataframe
            .sort_values(

                by=[

                    "F1",

                    "MCC",

                    "ROC_AUC",

                    "Recall"

                ],

                ascending=[

                    False,

                    False,

                    False,

                    False

                ]

            )
            .reset_index(

                drop=True

            )
            .loc[

                0,

                "Model"

            ]

        )

        passed = (

            self._text(

                selected_model

            )

            ==

            "lightgbm"

        )

        self._add(

            check_id="A08",

            category="Model Selection Leakage",

            check_name=(
                "AutoML selection uses "
                "development CV"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Development-only CV winner="
                f"{selected_model}."

            )

        )

    # ========================================================
    # OPTIMIZATION AUDIT
    # ========================================================

    def audit_optimization(self):

        dataframe = self._read_csv(

            self.paths[

                "optimization_report"

            ]

        )

        cohort = self._first(

            dataframe,

            [

                "Development_Cohort"

            ]

        )

        preprocessing = self._first(

            dataframe,

            [

                "Preprocessing"

            ]

        )

        temporal_accessed = self._first(

            dataframe,

            [

                "Temporal_Validation_Accessed"

            ]

        )

        passed = (

            str(

                self.development_year

            )

            in

            self._text(

                cohort

            )

            and

            "fold-isolated"

            in

            self._text(

                preprocessing

            )

            and

            not self._truthy(

                temporal_accessed

            )

        )

        self._add(

            check_id="A09",

            category="Hyperparameter Leakage",

            check_name=(
                "Optimization excludes "
                "temporal validation"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Cohort={cohort}; "

                f"preprocessing="
                f"{preprocessing}; "

                f"temporal accessed="
                f"{temporal_accessed}."

            )

        )

    # ========================================================
    # THRESHOLD AUDIT
    # ========================================================

    def audit_threshold(self):

        dataframe = self._read_csv(

            self.paths[

                "threshold_report"

            ]

        )

        probability_source = self._first(

            dataframe,

            [

                "Probability_Source"

            ]

        )

        cohort = self._first(

            dataframe,

            [

                "Development_Cohort"

            ]

        )

        temporal_accessed = self._first(

            dataframe,

            [

                "Temporal_Validation_Accessed"

            ]

        )

        report_threshold = float(

            self._first(

                dataframe,

                [

                    "Threshold",

                    "threshold"

                ]

            )

        )

        threshold_artifact = joblib.load(

            self.paths[

                "threshold_artifact"

            ]

        )

        if isinstance(

            threshold_artifact,

            dict

        ):

            artifact_threshold = float(

                threshold_artifact.get(

                    "threshold",

                    threshold_artifact.get(

                        "Threshold"

                    )

                )

            )

        else:

            artifact_threshold = float(

                threshold_artifact

            )

        passed = (

            "oof"

            in

            self._text(

                probability_source

            )

            and

            str(

                self.development_year

            )

            in

            self._text(

                cohort

            )

            and

            not self._truthy(

                temporal_accessed

            )

            and

            np.isclose(

                report_threshold,

                artifact_threshold,

                atol=1e-12

            )

        )

        self._add(

            check_id="A10",

            category="Threshold Leakage",

            check_name=(
                "Threshold selected from "
                "development OOF predictions"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Source={probability_source}; "

                f"cohort={cohort}; "

                f"temporal accessed="
                f"{temporal_accessed}; "

                f"report threshold="
                f"{report_threshold}; "

                f"artifact threshold="
                f"{artifact_threshold}."

            )

        )

    # ========================================================
    # CALIBRATION AUDIT
    # ========================================================

    def audit_calibration(self):

        artifact = joblib.load(

            self.paths[

                "calibration_artifact"

            ]

        )

        if not isinstance(

            artifact,

            dict

        ):

            self._add(

                check_id="A11",

                category="Calibration Leakage",

                check_name=(
                    "Calibration fitted on "
                    "development OOF"
                ),

                status="WARN",

                evidence=(

                    "Calibrator exists but contains "
                    "no provenance metadata."

                )

            )

            return

        fit_cohort = artifact.get(

            "fit_cohort"

        )

        probability_source = artifact.get(

            "fit_probability_source"

        )

        temporal_used = artifact.get(

            "temporal_validation_used_for_selection"

        )

        passed = (

            str(

                self.development_year

            )

            in

            self._text(

                fit_cohort

            )

            and

            "oof"

            in

            self._text(

                probability_source

            )

            and

            not self._truthy(

                temporal_used

            )

        )

        self._add(

            check_id="A11",

            category="Calibration Leakage",

            check_name=(
                "Calibration fitted on "
                "development OOF"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Fit cohort={fit_cohort}; "

                f"probability source="
                f"{probability_source}; "

                f"temporal used="
                f"{temporal_used}."

            )

        )

    # ========================================================
    # SHAP AUDIT
    # ========================================================

    def audit_shap(self):

        dataframe = self._read_csv(

            self.paths[

                "shap_metadata"

            ]

        )

        cohort = self._first(

            dataframe,

            [

                "Development_Cohort",

                "Explanation_Cohort"

            ]

        )

        temporal_used = self._first(

            dataframe,

            [

                "Temporal_Validation_Used_For_SHAP",

                "Temporal_Validation_Used_For_Ranking"

            ]

        )

        model_modified = self._first(

            dataframe,

            [

                "Model_Modified"

            ]

        )

        threshold_modified = self._first(

            dataframe,

            [

                "Threshold_Modified"

            ]

        )

        passed = (

            str(

                self.development_year

            )

            in

            self._text(

                cohort

            )

            and

            not self._truthy(

                temporal_used

            )

            and

            not self._truthy(

                model_modified

            )

            and

            not self._truthy(

                threshold_modified

            )

        )

        self._add(

            check_id="A12",

            category="Explainability Leakage",

            check_name=(
                "TreeSHAP excludes "
                "temporal validation"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Cohort={cohort}; "

                f"temporal used="
                f"{temporal_used}; "

                f"model modified="
                f"{model_modified}; "

                f"threshold modified="
                f"{threshold_modified}."

            )

        )

    # ========================================================
    # TEMPORAL VALIDATION AUDIT
    # ========================================================

    def audit_temporal_validation(self):

        dataframe = self._read_csv(

            self.paths[

                "temporal_validation"

            ]

        )

        development_cohort = self._first(

            dataframe,

            [

                "Development_Cohort"

            ]

        )

        validation_cohort = self._first(

            dataframe,

            [

                "Validation_Cohort"

            ]

        )

        threshold_source = self._first(

            dataframe,

            [

                "Threshold_Source"

            ]

        )

        threshold_modified = self._first(

            dataframe,

            [

                "Threshold_Modified_On_2024"

            ]

        )

        passed = (

            str(

                self.development_year

            )

            in

            self._text(

                development_cohort

            )

            and

            str(

                self.validation_year

            )

            in

            self._text(

                validation_cohort

            )

            and

            str(

                self.development_year

            )

            in

            self._text(

                threshold_source

            )

            and

            not self._truthy(

                threshold_modified

            )

        )

        self._add(

            check_id="A13",

            category="Temporal Validation Integrity",

            check_name=(
                "Temporal validation uses "
                "locked model and threshold"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Development="
                f"{development_cohort}; "

                f"validation="
                f"{validation_cohort}; "

                f"threshold source="
                f"{threshold_source}; "

                f"threshold modified="
                f"{threshold_modified}."

            )

        )

        self._add(

            check_id="A14",

            category="Temporal Validation Integrity",

            check_name=(
                "One-shot execution can "
                "be proven"
            ),

            status="WARN",

            evidence=(

                "Saved artifacts confirm locked "
                "settings but cannot prove how many "
                "times temporal evaluation was run."

            ),

            recommendation=(

                "Use immutable execution logs or "
                "preregistered run identifiers."

            )

        )

    # ========================================================
    # SUBGROUP AUDIT
    # ========================================================

    def audit_subgroup(self):

        dataframe = self._read_csv(

            self.paths[

                "subgroup_metadata"

            ]

        )

        values = {

            "Model_Retrained":

            self._first(

                dataframe,

                [

                    "Model_Retrained"

                ]

            ),

            "Preprocessing_Refitted":

            self._first(

                dataframe,

                [

                    "Preprocessing_Refitted"

                ]

            ),

            "Threshold_Modified":

            self._first(

                dataframe,

                [

                    "Threshold_Modified"

                ]

            ),

            "Subgroup_Specific_Thresholds":

            self._first(

                dataframe,

                [

                    "Subgroup_Specific_Thresholds"

                ]

            ),

            "Subgroup_Specific_Optimization":

            self._first(

                dataframe,

                [

                    "Subgroup_Specific_Optimization"

                ]

            )

        }

        passed = all(

            not self._truthy(

                value

            )

            for value in values.values()

        )

        self._add(

            check_id="A15",

            category="Subgroup Leakage",

            check_name=(
                "Subgroup audit does not "
                "modify pipeline"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence="; ".join(

                f"{key}={value}"

                for key, value in values.items()

            )

        )

    # ========================================================
    # PREDICTION INTEGRITY
    # ========================================================

    def audit_predictions(self):

        oof = self._read_csv(

            self.paths[

                "oof_predictions"

            ]

        )

        temporal = self._read_csv(

            self.paths[

                "temporal_predictions"

            ]

        )

        oof_valid = (

            "Development_Row_Index"

            in

            oof.columns

            and

            oof[

                "Development_Row_Index"

            ].is_unique

            and

            oof[

                "OOF_Probability"

            ].between(

                0,

                1

            ).all()

        )

        temporal_valid = (

            "Temporal_Row_Index"

            in

            temporal.columns

            and

            temporal[

                "Temporal_Row_Index"

            ].is_unique

            and

            temporal[

                "Predicted_Probability"

            ].between(

                0,

                1

            ).all()

            and

            temporal[

                "Locked_Threshold"

            ].nunique()

            ==

            1

        )

        passed = (

            oof_valid

            and

            temporal_valid

        )

        self._add(

            check_id="A16",

            category="Prediction Integrity",

            check_name=(
                "OOF and temporal prediction "
                "artifacts are valid"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"OOF rows={len(oof)}; "

                f"temporal rows={len(temporal)}; "

                f"OOF valid={oof_valid}; "

                f"temporal valid="
                f"{temporal_valid}."

            )

        )

    # ========================================================
    # PIPELINE INTEGRITY
    # ========================================================

    def audit_pipeline(self):

        pipeline_path = self.paths[

            "optimized_pipeline"

        ]

        pipeline = joblib.load(

            pipeline_path

        )

        named_steps = getattr(

            pipeline,

            "named_steps",

            {}

        )

        passed = (

            "preprocessor"

            in

            named_steps

            and

            "model"

            in

            named_steps

            and

            hasattr(

                named_steps[

                    "model"

                ],

                "booster_"

            )

        )

        self._add(

            check_id="A17",

            category="Pipeline Integrity",

            check_name=(
                "Locked optimized pipeline "
                "is fitted and loadable"
            ),

            status=(

                "PASS"

                if passed

                else "FAIL"

            ),

            evidence=(

                f"Pipeline steps="
                f"{list(named_steps.keys())}; "

                f"SHA256="
                f"{self._sha256(pipeline_path)}."

            )

        )

    # ========================================================
    # RUN ALL AUDITS
    # ========================================================

    def run_all(self):

        self.results = []

        audit_functions = [

            self.audit_required_artifacts,

            self.audit_feature_leakage,

            self.audit_temporal_separation,

            self.audit_signature_overlap,

            self.audit_preprocessing,

            self.audit_cross_validation,

            self.audit_automl,

            self.audit_optimization,

            self.audit_threshold,

            self.audit_calibration,

            self.audit_shap,

            self.audit_temporal_validation,

            self.audit_subgroup,

            self.audit_predictions,

            self.audit_pipeline

        ]

        for audit_function in audit_functions:

            try:

                audit_function()

            except Exception as error:

                self._add(

                    check_id=(

                        "ERROR_"

                        + audit_function.__name__

                    ),

                    category="Audit Runtime",

                    check_name=(

                        audit_function.__name__

                    ),

                    status="FAIL",

                    evidence=(

                        f"{type(error).__name__}: "
                        f"{error}"

                    ),

                    recommendation=(

                        "Inspect the referenced "
                        "artifact and rerun."

                    )

                )

        return self.to_dataframe()

    # ========================================================
    # RESULTS
    # ========================================================

    def to_dataframe(self):

        return pd.DataFrame(

            [

                asdict(result)

                for result in self.results

            ]

        )

    def summary(self):

        dataframe = self.to_dataframe()

        counts = (

            dataframe[

                "status"

            ].value_counts().to_dict()

            if not dataframe.empty

            else {}

        )

        pass_count = int(

            counts.get(

                "PASS",

                0

            )

        )

        warn_count = int(

            counts.get(

                "WARN",

                0

            )

        )

        fail_count = int(

            counts.get(

                "FAIL",

                0

            )

        )

        if fail_count > 0:

            overall_status = "FAIL"

        elif warn_count > 0:

            overall_status = (

                "PASS_WITH_REVIEW_ITEMS"

            )

        else:

            overall_status = "PASS"

        return {

            "total_checks":

            int(

                len(

                    dataframe

                )

            ),

            "pass_count":

            pass_count,

            "warn_count":

            warn_count,

            "fail_count":

            fail_count,

            "overall_status":

            overall_status

        }

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    def save_reports(
        self,
        output_directory
    ):

        output_directory = Path(

            output_directory

        )

        output_directory.mkdir(

            parents=True,

            exist_ok=True

        )

        detailed_path = (

            output_directory

            / "leakage_audit_detailed.csv"

        )

        summary_path = (

            output_directory

            / "leakage_audit_summary.csv"

        )

        json_path = (

            output_directory

            / "leakage_audit_report.json"

        )

        markdown_path = (

            output_directory

            / "leakage_audit_report.md"

        )

        detailed = self.to_dataframe()

        summary = self.summary()

        detailed.to_csv(

            detailed_path,

            index=False

        )

        pd.DataFrame(

            [

                summary

            ]

        ).to_csv(

            summary_path,

            index=False

        )

        json_payload = {

            "framework":

            "CogniGuard-ML",

            "development_year":

            self.development_year,

            "validation_year":

            self.validation_year,

            "target":

            self.target,

            "features":

            self.FEATURES,

            "summary":

            summary,

            "checks":

            detailed.to_dict(

                orient="records"

            )

        }

        json_path.write_text(

            json.dumps(

                json_payload,

                indent=2,

                default=str

            ),

            encoding="utf-8"

        )

        markdown_lines = [

            "# CogniGuard-ML Leakage-Resistance Audit",

            "",

            (
                f"- Overall status: "
                f"**{summary['overall_status']}**"
            ),

            (
                f"- Total checks: "
                f"**{summary['total_checks']}**"
            ),

            (
                f"- PASS: "
                f"**{summary['pass_count']}**"
            ),

            (
                f"- WARN: "
                f"**{summary['warn_count']}**"
            ),

            (
                f"- FAIL: "
                f"**{summary['fail_count']}**"
            ),

            "",

            (
                "| ID | Category | Check | "
                "Status | Evidence | Recommendation |"
            ),

            (
                "|---|---|---|---|---|---|"
            )

        ]

        for _, row in detailed.iterrows():

            evidence = str(

                row["evidence"]

            ).replace(

                "|",

                "\\|"

            )

            recommendation = str(

                row["recommendation"]

            ).replace(

                "|",

                "\\|"

            )

            markdown_lines.append(

                f"| {row['check_id']} "

                f"| {row['category']} "

                f"| {row['check_name']} "

                f"| **{row['status']}** "

                f"| {evidence} "

                f"| {recommendation} |"

            )

        markdown_lines.extend([

            "",

            (
                "PASS indicates that saved evidence "
                "satisfies the corresponding check."
            ),

            (
                "WARN identifies a proof limitation "
                "or interpretation item."
            ),

            (
                "FAIL identifies missing or "
                "contradictory evidence."
            ),

            "",

            (
                "Participant-level overlap requires "
                "a stable respondent identifier."
            ),

            (
                "One-shot temporal execution requires "
                "immutable execution provenance."
            )

        ])

        markdown_path.write_text(

            "\n".join(

                markdown_lines

            ),

            encoding="utf-8"

        )

        return {

            "detailed_csv":

            detailed_path,

            "summary_csv":

            summary_path,

            "json_report":

            json_path,

            "markdown_report":

            markdown_path

        }