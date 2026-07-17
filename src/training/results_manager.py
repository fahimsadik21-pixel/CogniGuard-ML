"""
==========================================================
CogniGuard-ML

Results Manager

Purpose:
Automatically save and update baseline model results.

Author:
SK Fahim Sadik
==========================================================
"""

import os
import pandas as pd


class ResultsManager:

    def __init__(self):

        self.path = "results/reports/baseline_results.csv"

    def save(

        self,

        model_name,

        metrics

    ):

        # ==============================================
        # Create Result Row
        # ==============================================

        row = {

            "Model": model_name

        }

        row.update(metrics)

        # ==============================================
        # Update Existing File
        # ==============================================

        if os.path.exists(self.path):

            df = pd.read_csv(

                self.path

            )

            # Remove previous result of same model
            df = df[

                df["Model"] != model_name

            ]

            df = pd.concat(

                [

                    df,

                    pd.DataFrame([row])

                ],

                ignore_index=True

            )

        else:

            df = pd.DataFrame(

                [row]

            )

        # ==============================================
        # Save
        # ==============================================

        df.to_csv(

            self.path,

            index=False

        )

        print("\nResults saved successfully.")

        print(

            "Location :",

            self.path

        )