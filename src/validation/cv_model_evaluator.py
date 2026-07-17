"""
==========================================================
CogniGuard-ML

Cross-Validated Baseline Model Evaluator

Purpose:
Evaluate candidate machine learning models using
stratified cross-validation on development data only.

The held-out test set is never accessed.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import pandas as pd

from sklearn.base import clone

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


class CVModelEvaluator:

    def __init__(
        self,
        models,
        X_train,
        y_train,
        n_splits=5,
        random_state=42
    ):

        self.models = models

        self.X_train = X_train

        self.y_train = y_train

        self.n_splits = n_splits

        self.random_state = random_state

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
                self.X_train,
                self.y_train
            ),

            start=1

        ):

            X_fold_train = self.X_train.iloc[
                train_index
            ]

            X_fold_validation = self.X_train.iloc[
                validation_index
            ]

            y_fold_train = self.y_train.iloc[
                train_index
            ]

            y_fold_validation = self.y_train.iloc[
                validation_index
            ]

            fold_model = clone(model)

            fold_model.fit(

                X_fold_train,

                y_fold_train

            )

            prediction = fold_model.predict(

                X_fold_validation

            )

            probability = fold_model.predict_proba(

                X_fold_validation

            )[:, 1]

            fold_metrics = {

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

                fold_metrics

            )

            print(

                f"Fold {fold_number}/{self.n_splits} "

                f"| ROC-AUC: "
                f"{fold_metrics['ROC_AUC']:.4f} "

                f"| F1: "
                f"{fold_metrics['F1']:.4f} "

                f"| Recall: "
                f"{fold_metrics['Recall']:.4f}"

            )

        fold_dataframe = pd.DataFrame(

            fold_results

        )

        # ==================================================
        # Mean Metrics
        # ==================================================

        mean_metrics = fold_dataframe.mean()

        # ==================================================
        # Standard Deviation Metrics
        # ==================================================

        std_metrics = fold_dataframe.std(

            ddof=0

        )

        model_result = {

            "Model": model_name,

            "CV_Folds": self.n_splits

        }

        for metric in fold_dataframe.columns:

            model_result[metric] = (

                mean_metrics[metric]

            )

            model_result[

                f"{metric}_Std"

            ] = std_metrics[metric]

        return model_result, fold_dataframe

    # ======================================================
    # Evaluate All Candidate Models
    # ======================================================

    def evaluate_all(self):

        summary_results = []

        detailed_results = []

        for model_name, model in self.models.items():

            model_result, fold_dataframe = (

                self._evaluate_model(

                    model_name,

                    model

                )

            )

            summary_results.append(

                model_result

            )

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

            detailed_results.append(

                fold_dataframe

            )

        summary_dataframe = pd.DataFrame(

            summary_results

        )

        detailed_dataframe = pd.concat(

            detailed_results,

            ignore_index=True

        )

        return (

            summary_dataframe,

            detailed_dataframe

        )