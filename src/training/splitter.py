"""
==========================================================
CogniGuard-ML

Dataset Splitter

Purpose:
Create reproducible train-test split.

Author:
SK Fahim Sadik
==========================================================
"""

from sklearn.model_selection import train_test_split


class DatasetSplitter:

    def __init__(self, dataframe, target):

        self.df = dataframe
        self.target = target

    def split(self):

        X = self.df.drop(
            columns=[self.target]
        )

        y = self.df[self.target]

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=0.20,

            random_state=42,

            stratify=y

        )

        print("\nTrain Shape :", X_train.shape)

        print("Test Shape :", X_test.shape)

        print("\nTrain Target Distribution")

        print(y_train.value_counts())

        print("\nTest Target Distribution")

        print(y_test.value_counts())

        return (

            X_train,
            X_test,

            y_train,
            y_test

        )