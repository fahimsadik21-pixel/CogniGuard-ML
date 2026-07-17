"""
==========================================================
CogniGuard-ML

Leakage-Resistant Threshold Optimizer

Purpose:
Select a classification threshold using development-only
out-of-fold probabilities.

The threshold is selected under a pre-specified minimum
recall constraint for early cognitive decline risk
screening.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score,
    confusion_matrix
)


class ThresholdOptimizer:

    def __init__(
        self,
        minimum_recall=0.80,
        threshold_start=0.05,
        threshold_end=0.95,
        threshold_step=0.001
    ):

        self.minimum_recall = minimum_recall

        self.threshold_start = threshold_start

        self.threshold_end = threshold_end

        self.threshold_step = threshold_step

        self.results = None

        self.selected_result = None

    # ======================================================
    # Evaluate Single Threshold
    # ======================================================

    def _evaluate_threshold(
        self,
        y_true,
        probability,
        threshold
    ):

        prediction = (

            probability >= threshold

        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(

            y_true,
            prediction,
            labels=[0, 1]

        ).ravel()

        specificity = (

            tn / (tn + fp)

            if (tn + fp) > 0

            else 0.0

        )

        negative_predictive_value = (

            tn / (tn + fn)

            if (tn + fn) > 0

            else 0.0

        )

        return {

            "Threshold":
            float(threshold),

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
                prediction,
                zero_division=0
            ),

            "Recall":
            recall_score(
                y_true,
                prediction,
                zero_division=0
            ),

            "Specificity":
            specificity,

            "Negative_Predictive_Value":
            negative_predictive_value,

            "F1":
            f1_score(
                y_true,
                prediction,
                zero_division=0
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

            "True_Negative":
            int(tn),

            "False_Positive":
            int(fp),

            "False_Negative":
            int(fn),

            "True_Positive":
            int(tp)

        }

    # ======================================================
    # Optimize Threshold
    # ======================================================

    def optimize(
        self,
        y_true,
        probability
    ):

        y_true = np.asarray(

            y_true

        ).astype(int)

        probability = np.asarray(

            probability

        ).astype(float)

        thresholds = np.arange(

            self.threshold_start,

            self.threshold_end
            + self.threshold_step,

            self.threshold_step

        )

        threshold_results = []

        for threshold in thresholds:

            result = self._evaluate_threshold(

                y_true=y_true,

                probability=probability,

                threshold=threshold

            )

            threshold_results.append(

                result

            )

        self.results = pd.DataFrame(

            threshold_results

        )

        eligible_results = self.results[

            self.results["Recall"]

            >=

            self.minimum_recall

        ].copy()

        if eligible_results.empty:

            raise RuntimeError(

                "No threshold satisfies the minimum "
                "recall constraint."

            )

        eligible_results = eligible_results.sort_values(

            by=[

                "F1",

                "MCC",

                "Balanced_Accuracy",

                "Precision"

            ],

            ascending=[

                False,

                False,

                False,

                False

            ]

        ).reset_index(

            drop=True

        )

        self.selected_result = (

            eligible_results.iloc[0].copy()

        )

        return self.selected_result

    # ======================================================
    # Return Full Threshold Table
    # ======================================================

    def get_results(self):

        if self.results is None:

            raise RuntimeError(

                "Threshold optimization has not "
                "been performed."

            )

        return self.results.copy()

    # ======================================================
    # Return Selected Threshold
    # ======================================================

    def get_selected_threshold(self):

        if self.selected_result is None:

            raise RuntimeError(

                "Threshold optimization has not "
                "been performed."

            )

        return float(

            self.selected_result["Threshold"]

        )