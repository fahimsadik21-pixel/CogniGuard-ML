"""
==========================================================
CogniGuard-ML

Leakage-Resistant Temporal CV Evaluator

Purpose:
Evaluate candidate machine learning models using
fold-isolated preprocessing and stratified cross-validation
on the BRFSS 2023 development cohort only.

Each preprocessing pipeline is fitted exclusively on the
training partition of the corresponding CV fold.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    cohen_kappa_score,
    brier_score_loss
)

from sklearn.model_selection import StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder


class TemporalCVEvaluator:

    def __init__(
        self,
        models,
        X,
        y,
        continuous_features,
        categorical_features,
        n_splits=5,
        random_state=42
    ):

        self.models = models

        self.X = X

        self.y = y

        self.continuous_features = continuous_features

        self.categorical_features = categorical_features

        self.n_splits = n_splits

        self.random_state = random_state

    # ======================================================
    # Build Fold-Isolated Preprocessor
    # ======================================================

    def _build_preprocessor(self):

        continuous_pipeline = Pipeline(

            steps=[

                (
                    "imputer",

                    SimpleImputer(
                        strategy="median"
                    )
                )

            ]

        )

        categorical_pipeline = Pipeline(

            steps=[

                (
                    "imputer",

                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),

                (
                    "encoder",

                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                        dtype=np.float32
                    )
                )

            ]

        )

        preprocessor = ColumnTransformer(

            transformers=[

                (
                    "continuous",

                    continuous_pipeline,

                    self.continuous_features

                ),

                (
                    "categorical",

                    categorical_pipeline,

                    self.categorical_features

                )

            ],

            remainder="drop"

        )

        return preprocessor

    # ======================================================
    # Build Fold Pipeline
    # ======================================================

    def _build_pipeline(self, model):

        return Pipeline(

            steps=[

                (
                    "preprocessor",

                    self._build_preprocessor()

                ),

                (
                    "model",

                    clone(model)

                )

            ]

        )

    # ======================================================
    # Evaluate Single Model
    # ======================================================

    def _evaluate_model(
        self,
        model_name,
        model
    ):

        cross_validator = StratifiedKFold(

            n_splits=self.n_splits,

            shuffle=True,

            random_state=self.random_state

        )

        fold_results = []

        print(
            f"\nEvaluating {model_name}..."
        )

        for fold_number, (
            train_index,
            validation_index
        ) in enumerate(

            cross_validator.split(
                self.X,
                self.y
            ),

            start=1

        ):

            X_fold_train = self.X.iloc[

                train_index

            ].copy()

            X_fold_validation = self.X.iloc[

                validation_index

            ].copy()

            y_fold_train = self.y.iloc[

                train_index

            ].copy()

            y_fold_validation = self.y.iloc[

                validation_index

            ].copy()

            pipeline = self._build_pipeline(

                model

            )

            pipeline.fit(

                X_fold_train,

                y_fold_train

            )

            prediction = pipeline.predict(

                X_fold_validation

            )

            probability = pipeline.predict_proba(

                X_fold_validation

            )[:, 1]

            metrics = {

                "Accuracy": accuracy_score(
                    y_fold_validation,
                    prediction
                ),

                "Balanced_Accuracy":
                balanced_accuracy_score(
                    y_fold_validation,
                    prediction
                ),

                "Precision": precision_score(
                    y_fold_validation,
                    prediction,
                    zero_division=0
                ),

                "Recall": recall_score(
                    y_fold_validation,
                    prediction,
                    zero_division=0
                ),

                "F1": f1_score(
                    y_fold_validation,
                    prediction,
                    zero_division=0
                ),

                "ROC_AUC": roc_auc_score(
                    y_fold_validation,
                    probability
                ),

                "MCC": matthews_corrcoef(
                    y_fold_validation,
                    prediction
                ),

                "Cohen_Kappa": cohen_kappa_score(
                    y_fold_validation,
                    prediction
                ),

                "Brier_Score": brier_score_loss(
                    y_fold_validation,
                    probability
                )

            }

            fold_results.append(

                metrics

            )

            print(

                f"Fold {fold_number}/{self.n_splits} "

                f"| ROC-AUC: "
                f"{metrics['ROC_AUC']:.4f} "

                f"| F1: "
                f"{metrics['F1']:.4f} "

                f"| Recall: "
                f"{metrics['Recall']:.4f}"

            )

        fold_dataframe = pd.DataFrame(

            fold_results

        )

        mean_metrics = fold_dataframe.mean()

        std_metrics = fold_dataframe.std(

            ddof=0

        )

        summary = {

            "Model": model_name,

            "CV_Folds": self.n_splits,

            "Preprocessing":
            "Fold-Isolated"

        }

        for metric in fold_dataframe.columns:

            summary[metric] = mean_metrics[metric]

            summary[

                f"{metric}_Std"

            ] = std_metrics[metric]

        fold_dataframe.insert(

            0,

            "Model",

            model_name

        )

        fold_dataframe.insert(

            1,

            "Fold",

            range(
                1,
                self.n_splits + 1
            )

        )

        fold_dataframe.insert(

            2,

            "Preprocessing",

            "Fold-Isolated"

        )

        return summary, fold_dataframe

    # ======================================================
    # Evaluate All Candidate Models
    # ======================================================

    def evaluate_all(self):

        summaries = []

        fold_details = []

        for model_name, model in self.models.items():

            summary, details = (

                self._evaluate_model(

                    model_name,

                    model

                )

            )

            summaries.append(

                summary

            )

            fold_details.append(

                details

            )

        summary_dataframe = pd.DataFrame(

            summaries

        )

        fold_dataframe = pd.concat(

            fold_details,

            ignore_index=True

        )

        return (

            summary_dataframe,

            fold_dataframe

        )