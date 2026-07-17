"""
==========================================================
CogniGuard-ML

Module:
Leakage Rules

Purpose:
Define feature categories before model training.

==========================================================
"""

# --------------------------------------------------------
# TARGET VARIABLE
# --------------------------------------------------------

TARGET = "CIMEMLO1"

# --------------------------------------------------------
# SAFE FEATURES
# --------------------------------------------------------

SAFE_FEATURES = [

    "_AGE80",
    "SEXVAR",
    "_BMI5",
    "_RACE",
    "EDUCA",
    "INCOME3",

    "SMOKE100",
    "ALCDAY4",

    "_TOTINDA",

    "SLEPTIM1",

    "BPHIGH6",

    "DIABETE4"

]

# --------------------------------------------------------
# INVESTIGATE FEATURES
# --------------------------------------------------------

INVESTIGATE_FEATURES = [

    "GENHLTH",

    "MENTHLTH",

    "PHYSHLTH"

]

# --------------------------------------------------------
# LEAKAGE FEATURES
# --------------------------------------------------------

LEAKAGE_FEATURES = [

    "CIMEMLOS",

    "CIMEMMOD",

    "CIFLSHOT",

    "CIHSDIFF"

]