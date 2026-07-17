"""
==========================================================
CogniGuard-ML

Pipeline Manager

Purpose:
Manage the complete CogniGuard-ML workflow.

Author:
SK Fahim Sadik
==========================================================
"""


class PipelineManager:

    def __init__(self):

        self.steps = [

            "Dataset Verification",

            "Dataset Merge",

            "Preprocessing",

            "Encoding",

            "Train/Test Split",

            "Baseline Models",

            "AutoML Model Selection",

            "Hyperparameter Optimization",

            "Threshold Optimization",

            "SHAP Explainability",

            "Calibration",

            "External Validation",

            "Final Report"

        ]

    def run(self):

        print("=" * 60)
        print("COGNIGUARD-ML PIPELINE")
        print("=" * 60)

        print("\nWorkflow\n")

        for i, step in enumerate(self.steps, start=1):

            print(f"{i:02d}. {step}")

        print("\nPipeline Ready.")