"""
==========================================================
CogniGuard-ML

Selected Clinical Features
Version : 1.0
==========================================================
"""

TARGET = "CIMEMLO1"

SELECTED_FEATURES = [

    # Demographics
    "_AGE80",
    "SEXVAR",
    "_RACE",
    "MARITAL",
    "EDUCA",
    "INCOME3",
    "EMPLOY1",

    # Lifestyle
    "_BMI5",
    "SMOKE100",
    "ALCDAY4",
    "_TOTINDA",

    # General Health
    "GENHLTH",
    "PHYSHLTH",
    "MENTHLTH",

    # Chronic Diseases
    "DIABETE4",
    "CHCKDNY2",
    "CVDCRHD4",
    "CVDSTRK3",
    "CHCCOPD3",

    # Arthritis
    "HAVARTH4"
]