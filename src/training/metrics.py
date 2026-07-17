"""
==========================================================
CogniGuard-ML

Evaluation Metrics

Purpose:
Common evaluation metrics for all ML models.

Author:
SK Fahim Sadik
==========================================================
"""

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    roc_auc_score,

    balanced_accuracy_score,

    matthews_corrcoef,

    cohen_kappa_score,

    brier_score_loss,

    confusion_matrix

)


class MetricsEvaluator:

    @staticmethod
    def evaluate(

        y_true,

        prediction,

        probability

    ):

        results = {

            "Accuracy":

                accuracy_score(
                    y_true,
                    prediction
                ),

            "Balanced_Accuracy":

                balanced_accuracy_score(
                    y_true,
                    prediction
                ),

            "Precision":

                precision_score(
                    y_true,
                    prediction
                ),

            "Recall":

                recall_score(
                    y_true,
                    prediction
                ),

            "F1":

                f1_score(
                    y_true,
                    prediction
                ),

            "ROC_AUC":

                roc_auc_score(
                    y_true,
                    probability
                ),

            "MCC":

                matthews_corrcoef(
                    y_true,
                    prediction
                ),

            "Cohen_Kappa":

                cohen_kappa_score(
                    y_true,
                    prediction
                ),

            "Brier_Score":

                brier_score_loss(
                    y_true,
                    probability
                )

        }

        matrix = confusion_matrix(

            y_true,

            prediction

        )

        return results, matrix