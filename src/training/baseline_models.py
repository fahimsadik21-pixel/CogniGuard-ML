"""
==========================================================
CogniGuard-ML

Baseline Models

Purpose:
Train baseline machine learning models.

Models:
1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

Author:
SK Fahim Sadik
==========================================================
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.training.metrics import MetricsEvaluator


class BaselineModels:

    def __init__(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ):

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    # ======================================================
    # Logistic Regression
    # ======================================================

    def logistic_regression(self):

        print("\nTraining Logistic Regression...")

        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )

        model.fit(self.X_train, self.y_train)

        prediction = model.predict(self.X_test)

        probability = model.predict_proba(self.X_test)[:, 1]

        results, matrix = MetricsEvaluator.evaluate(
            self.y_test,
            prediction,
            probability
        )

        return model, results, matrix

    # ======================================================
    # Random Forest
    # ======================================================

    def random_forest(self):

        print("\nTraining Random Forest...")

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

        model.fit(self.X_train, self.y_train)

        prediction = model.predict(self.X_test)

        probability = model.predict_proba(self.X_test)[:, 1]

        results, matrix = MetricsEvaluator.evaluate(
            self.y_test,
            prediction,
            probability
        )

        return model, results, matrix

    # ======================================================
    # XGBoost
    # ======================================================

    def xgboost(self):

        print("\nTraining XGBoost...")

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )

        model.fit(self.X_train, self.y_train)

        prediction = model.predict(self.X_test)

        probability = model.predict_proba(self.X_test)[:, 1]

        results, matrix = MetricsEvaluator.evaluate(
            self.y_test,
            prediction,
            probability
        )

        return model, results, matrix

    # ======================================================
    # LightGBM
    # ======================================================

    def lightgbm(self):

        print("\nTraining LightGBM...")

        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            random_state=42,
            class_weight="balanced",
            verbose=-1
        )

        model.fit(self.X_train, self.y_train)

        prediction = model.predict(self.X_test)

        probability = model.predict_proba(self.X_test)[:, 1]

        results, matrix = MetricsEvaluator.evaluate(
            self.y_test,
            prediction,
            probability
        )

        return model, results, matrix

    # ======================================================
    # CatBoost
    # ======================================================

    def catboost(self):

        print("\nTraining CatBoost...")

        model = CatBoostClassifier(
            iterations=200,
            learning_rate=0.1,
            depth=6,
            random_seed=42,
            verbose=False
        )

        model.fit(
            self.X_train,
            self.y_train
        )

        prediction = model.predict(
            self.X_test
        )

        probability = model.predict_proba(
            self.X_test
        )[:, 1]

        results, matrix = MetricsEvaluator.evaluate(
            self.y_test,
            prediction,
            probability
        )

        return model, results, matrix