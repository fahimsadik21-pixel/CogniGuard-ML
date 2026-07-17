"""
==========================================================
CogniGuard-ML

Temporal LightGBM Hyperparameter Optimizer

Purpose:
Perform leakage-resistant LightGBM hyperparameter
optimization using BRFSS 2023 development data only.

All preprocessing operations are independently fitted
inside each cross-validation training fold.

BRFSS 2024 is never accessed during optimization.

Author:
SK Fahim Sadik
==========================================================
"""

import numpy as np
import optuna

from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer

from sklearn.metrics import roc_auc_score

from sklearn.model_selection import StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import OneHotEncoder


class TemporalLightGBMOptimizer:

    def __init__(
        self,
        X,
        y,
        continuous_features,
        categorical_features,
        n_splits=5,
        random_state=42
    ):

        self.X = X

        self.y = y

        self.continuous_features = continuous_features

        self.categorical_features = categorical_features

        self.n_splits = n_splits

        self.random_state = random_state

        self.study = None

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
    # Build LightGBM Model
    # ======================================================

    def _build_model(self, parameters):

        model = LGBMClassifier(

            objective="binary",

            n_estimators=parameters[
                "n_estimators"
            ],

            learning_rate=parameters[
                "learning_rate"
            ],

            num_leaves=parameters[
                "num_leaves"
            ],

            max_depth=parameters[
                "max_depth"
            ],

            min_child_samples=parameters[
                "min_child_samples"
            ],

            subsample=parameters[
                "subsample"
            ],

            colsample_bytree=parameters[
                "colsample_bytree"
            ],

            reg_alpha=parameters[
                "reg_alpha"
            ],

            reg_lambda=parameters[
                "reg_lambda"
            ],

            class_weight="balanced",

            random_state=self.random_state,

            n_jobs=-1,

            verbosity=-1

        )

        return model

    # ======================================================
    # Build Fold Pipeline
    # ======================================================

    def _build_pipeline(self, parameters):

        pipeline = Pipeline(

            steps=[

                (
                    "preprocessor",

                    self._build_preprocessor()

                ),

                (
                    "model",

                    self._build_model(
                        parameters
                    )

                )

            ]

        )

        return pipeline

    # ======================================================
    # Optuna Objective
    # ======================================================

    def objective(self, trial):

        parameters = {

            "n_estimators":
            trial.suggest_int(

                "n_estimators",

                100,

                600

            ),

            "learning_rate":
            trial.suggest_float(

                "learning_rate",

                0.01,

                0.20,

                log=True

            ),

            "num_leaves":
            trial.suggest_int(

                "num_leaves",

                15,

                127

            ),

            "max_depth":
            trial.suggest_int(

                "max_depth",

                3,

                12

            ),

            "min_child_samples":
            trial.suggest_int(

                "min_child_samples",

                10,

                100

            ),

            "subsample":
            trial.suggest_float(

                "subsample",

                0.6,

                1.0

            ),

            "colsample_bytree":
            trial.suggest_float(

                "colsample_bytree",

                0.6,

                1.0

            ),

            "reg_alpha":
            trial.suggest_float(

                "reg_alpha",

                1e-8,

                10.0,

                log=True

            ),

            "reg_lambda":
            trial.suggest_float(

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

                parameters

            )

            pipeline.fit(

                X_fold_train,

                y_fold_train

            )

            probability = pipeline.predict_proba(

                X_fold_validation

            )[:, 1]

            fold_auc = roc_auc_score(

                y_fold_validation,

                probability

            )

            fold_scores.append(

                fold_auc

            )

            running_mean = float(

                np.mean(
                    fold_scores
                )

            )

            trial.report(

                running_mean,

                step=fold_number

            )

            if trial.should_prune():

                raise optuna.TrialPruned()

        mean_auc = float(

            np.mean(
                fold_scores
            )

        )

        std_auc = float(

            np.std(
                fold_scores
            )

        )

        trial.set_user_attr(

            "cv_auc_std",

            std_auc

        )

        return mean_auc

    # ======================================================
    # Optimize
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

            study_name=(
                "CogniGuard_Temporal_"
                "LightGBM_Optimization"
            )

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
    # Best Score
    # ======================================================

    def get_best_score(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        return self.study.best_value

    # ======================================================
    # Best Score Standard Deviation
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
    # Train Final Development Pipeline
    # ======================================================

    def train_best_pipeline(self):

        if self.study is None:

            raise RuntimeError(

                "Optimization has not been performed."

            )

        best_parameters = (

            self.get_best_parameters()

        )

        pipeline = self._build_pipeline(

            best_parameters

        )

        pipeline.fit(

            self.X,

            self.y

        )

        return pipeline