"""
==========================================================
CogniGuard-ML

LightGBM Hyperparameter Optimizer

Purpose:
Leakage-resistant LightGBM hyperparameter optimization
using Optuna and Stratified Cross-Validation.

Important:
The held-out test set is NOT used during optimization.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import optuna

from lightgbm import LGBMClassifier

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


class LightGBMOptimizer:

    def __init__(
        self,
        X_train,
        y_train,
        n_splits=5,
        random_state=42
    ):

        self.X_train = X_train
        self.y_train = y_train

        self.n_splits = n_splits
        self.random_state = random_state

        self.study = None

    # ======================================================
    # Build Model
    # ======================================================

    def _build_model(self, params):

        model = LGBMClassifier(

            objective="binary",

            n_estimators=params["n_estimators"],

            learning_rate=params["learning_rate"],

            num_leaves=params["num_leaves"],

            max_depth=params["max_depth"],

            min_child_samples=params["min_child_samples"],

            subsample=params["subsample"],

            colsample_bytree=params["colsample_bytree"],

            reg_alpha=params["reg_alpha"],

            reg_lambda=params["reg_lambda"],

            class_weight="balanced",

            random_state=self.random_state,

            n_jobs=-1,

            verbosity=-1

        )

        return model

    # ======================================================
    # Optuna Objective
    # ======================================================

    def objective(self, trial):

        params = {

            "n_estimators": trial.suggest_int(
                "n_estimators",
                100,
                600
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.20,
                log=True
            ),

            "num_leaves": trial.suggest_int(
                "num_leaves",
                15,
                127
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                3,
                12
            ),

            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                10,
                100
            ),

            "subsample": trial.suggest_float(
                "subsample",
                0.6,
                1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.6,
                1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                1e-8,
                10.0,
                log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                1e-8,
                10.0,
                log=True
            )

        }

        cross_validator = StratifiedKFold(

            n_splits=self.n_splits,

            shuffle=True,

            random_state=self.random_state

        )

        fold_scores = []

        for fold_number, (train_index, validation_index) in enumerate(
            cross_validator.split(
                self.X_train,
                self.y_train
            ),
            start=1
        ):

            X_fold_train = self.X_train.iloc[train_index]

            X_fold_validation = self.X_train.iloc[
                validation_index
            ]

            y_fold_train = self.y_train.iloc[train_index]

            y_fold_validation = self.y_train.iloc[
                validation_index
            ]

            model = self._build_model(params)

            model.fit(

                X_fold_train,

                y_fold_train

            )

            validation_probability = model.predict_proba(

                X_fold_validation

            )[:, 1]

            fold_auc = roc_auc_score(

                y_fold_validation,

                validation_probability

            )

            fold_scores.append(fold_auc)

            # ==================================================
            # Report Intermediate CV Performance to Optuna
            # ==================================================

            running_mean = float(

                np.mean(fold_scores)

            )

            trial.report(

                running_mean,

                step=fold_number

            )

            if trial.should_prune():

                raise optuna.TrialPruned()

        mean_auc = float(

            np.mean(fold_scores)

        )

        std_auc = float(

            np.std(fold_scores)

        )

        trial.set_user_attr(

            "cv_auc_std",

            std_auc

        )

        return mean_auc

    # ======================================================
    # Optimization
    # ======================================================

    def optimize(
        self,
        n_trials=30
    ):

        sampler = optuna.samplers.TPESampler(

            seed=self.random_state

        )

        pruner = optuna.pruners.MedianPruner(

            n_startup_trials=5,

            n_warmup_steps=2

        )

        self.study = optuna.create_study(

            direction="maximize",

            sampler=sampler,

            pruner=pruner,

            study_name="CogniGuard_LightGBM_Optimization"

        )

        self.study.optimize(

            self.objective,

            n_trials=n_trials,

            gc_after_trial=True,

            show_progress_bar=True

        )

        return self.study

    # ======================================================
    # Best Parameters
    # ======================================================

    def get_best_parameters(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        return self.study.best_params

    # ======================================================
    # Best CV Score
    # ======================================================

    def get_best_score(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        return self.study.best_value

    # ======================================================
    # Best CV Standard Deviation
    # ======================================================

    def get_best_score_std(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        return self.study.best_trial.user_attrs.get(

            "cv_auc_std",

            np.nan

        )

    # ======================================================
    # Retrain Optimized Model
    # ======================================================

    def train_best_model(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        best_parameters = self.get_best_parameters()

        model = self._build_model(

            best_parameters

        )

        model.fit(

            self.X_train,

            self.y_train

        )

        return model