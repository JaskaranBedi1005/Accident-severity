"""Shared data cleaning + feature engineering.

Used by the notebooks AND the Streamlit app, so the model always sees
data prepared in exactly the same way.
"""
import pandas as pd

TARGET = "Accident_severity"
CLASS_ORDER = ["Slight Injury", "Serious Injury", "Fatal injury"]

# Columns that describe the casualty / outcome of the accident. They are only
# known AFTER the accident happened, so using them to predict severity is
# data leakage (Casualty_severity is practically the answer itself).
LEAKAGE_COLS = [
    "Number_of_casualties",
    "Casualty_class",
    "Sex_of_casualty",
    "Age_band_of_casualty",
    "Casualty_severity",
    "Work_of_casuality",
    "Fitness_of_casuality",
]

# Columns that identify an accident (rows of the same accident share these).
ACCIDENT_KEY = [
    "Time", "Day_of_week", "Area_accident_occured", "Road_surface_conditions",
    "Light_conditions", "Weather_conditions", "Type_of_collision",
    "Number_of_vehicles_involved", "Number_of_casualties",
]

# Text fixes for known typos / corruption in the raw Kaggle file.
TEXT_FIXES = {
    "statioNot a Pedestrianry": "stationary",   # bad find-and-replace in source data
    "41?100Q": "41-100Q",                       # broken en-dash
    "NormalNormal": "Normal",
}


def add_accident_id(df: pd.DataFrame) -> pd.Series:
    """Give consecutive rows that belong to the same accident the same id.

    The dataset has one row per vehicle/person, so a single accident can
    appear 2-4 times with the same label. We need this id to split data by
    accident (otherwise the model 'memorises' accidents -> inflated scores).
    """
    key = df[ACCIDENT_KEY].astype("string").fillna("").agg("|".join, axis=1)
    return (key != key.shift()).cumsum().rename("accident_id")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        s = df[c].astype("string").str.strip()
        for bad, good in TEXT_FIXES.items():
            s = s.str.replace(bad, good, regex=False)
        df[c] = s

    # Missing / placeholder values -> explicit "Unknown" category
    df[obj_cols] = df[obj_cols].replace({"": pd.NA, "na": pd.NA})
    df[obj_cols] = df[obj_cols].fillna("Unknown")

    # Inconsistent labels
    if "Lanes_or_Medians" in df:
        df["Lanes_or_Medians"] = df["Lanes_or_Medians"].replace({"other": "Other"})
    # Defect codes '5' and '7' are undocumented numeric codes -> group them
    if "Defect_of_vehicle" in df:
        df["Defect_of_vehicle"] = df["Defect_of_vehicle"].replace({"5": "Defect", "7": "Defect"})
    return df


def time_of_day(h: int) -> str:
    if 5 <= h < 12:
        return "Morning"
    if 12 <= h < 17:
        return "Afternoon"
    if 17 <= h < 21:
        return "Evening"
    return "Night"


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.hour
    df["Hour"] = df["Hour"].fillna(df["Hour"].median()).astype(int)
    df["Time_of_day"] = df["Hour"].map(time_of_day)
    df["Is_weekend"] = df["Day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw dataframe -> model-ready feature dataframe (no target)."""
    df = engineer(clean(df))
    drop = ["Num", "Time", TARGET, *LEAKAGE_COLS]
    return df.drop(columns=[c for c in drop if c in df.columns])


NUMERIC_FEATURES = ["Hour", "Number_of_vehicles_involved", "Is_weekend"]

# Final feature set (chosen from EDA + permutation importance + validation comparison).
# Driver education/sex, vehicle owner/service-year/defect, lanes, alignment, area,
# movement and cause added noise without improving macro F1, so they are dropped.
SELECTED_FEATURES = [
    "Day_of_week", "Hour", "Time_of_day", "Is_weekend",                    # time
    "Light_conditions", "Weather_conditions", "Road_surface_conditions",   # environment
    "Types_of_Junction",                                                   # road
    "Number_of_vehicles_involved", "Type_of_collision", "Type_of_vehicle", # accident
    "Age_band_of_driver", "Driving_experience",                            # driver
]

# ---- Engineered features (added on top of SELECTED_FEATURES) ---------------------
AGE_ORDER = {"Under 18": 0, "18-30": 1, "31-50": 2, "Over 51": 3}
EXPERIENCE_ORDER = {"No Licence": 0, "Below 1yr": 1, "1-2yr": 2, "2-5yr": 3, "5-10yr": 4, "Above 10yr": 5}
ENGINEERED_FEATURES = ["Driver_age_num", "Experience_num", "Is_dark", "Single_vehicle", "Hour_sin", "Hour_cos"]


def add_engineered(X: pd.DataFrame) -> pd.DataFrame:
    """Extra numeric features that make known risk patterns easy for trees to use.

    - age band / experience as ordered numbers (trees can split "younger than X")
    - Is_dark: any darkness condition; Single_vehicle: 1 vehicle (EDA: ~2x more severe)
    - hour as a point on a 24-hour circle, so 23:00 and 01:00 count as close together
    """
    import numpy as np
    X = X.copy()
    X["Driver_age_num"] = X["Age_band_of_driver"].map(AGE_ORDER).fillna(-1)
    X["Experience_num"] = X["Driving_experience"].map(EXPERIENCE_ORDER).fillna(-1)
    X["Is_dark"] = X["Light_conditions"].astype(str).str.startswith("Darkness").astype(int)
    X["Single_vehicle"] = (X["Number_of_vehicles_involved"] == 1).astype(int)
    X["Hour_sin"] = np.sin(2 * np.pi * X["Hour"] / 24)
    X["Hour_cos"] = np.cos(2 * np.pi * X["Hour"] / 24)
    return X


MODEL_FEATURES = SELECTED_FEATURES + ENGINEERED_FEATURES


def model_input(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw rows (CSV or app form) -> exactly the columns the final model expects."""
    return add_engineered(prepare_features(raw)[SELECTED_FEATURES])[MODEL_FEATURES]
