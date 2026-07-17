"""
==========================================================
CogniGuard-ML
Configuration File

Research Title:
CogniGuard-ML: A Leakage-Resistant Explainable Automated
Machine Learning Framework for Early Cognitive Function
Decline Risk Prediction Using Population Health Data

Author: SK Fahim Sadik
==========================================================
"""

from pathlib import Path

# --------------------------------------------------------
# Project Paths
# --------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "Dataset"

SRC_DIR = PROJECT_ROOT / "src"

RESULT_DIR = PROJECT_ROOT / "results"

PAPER_DIR = PROJECT_ROOT / "paper"

# --------------------------------------------------------
# Dataset Files
# --------------------------------------------------------

DATASETS = {
    2021: DATASET_DIR / "2021.XPT",
    2022: DATASET_DIR / "2022.XPT",
    2023: DATASET_DIR / "2023.XPT",
    2024: DATASET_DIR / "2024.XPT",
}

# --------------------------------------------------------
# Random Seed
# --------------------------------------------------------

RANDOM_STATE = 42

# --------------------------------------------------------
# Research Configuration
# --------------------------------------------------------

PROJECT_NAME = "CogniGuard-ML"

TARGET_VARIABLE = None

YEARS = [2021, 2022, 2023, 2024]