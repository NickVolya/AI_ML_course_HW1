import numpy as np
import pandas as pd

NUM_COLS = ["year", "km_driven", "mileage", "engine", "max_power"]
CAT_COLS = ["fuel", "seller_type", "transmission", "owner", "seats"]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "selling_price"


def _parse_number_with_units(value):
    if pd.isna(value):
        return np.nan
    tokens = str(value).split()
    if not tokens:
        return np.nan
    try:
        return float(tokens[0])
    except ValueError:
        return 0.0


def preprocess_raw(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.drop(columns=[c for c in ("name", "torque") if c in df.columns])

    for col in ("mileage", "engine", "max_power"):
        if col in df.columns:
            df[col] = df[col].apply(_parse_number_with_units)

    if "seats" in df.columns:
        df["seats"] = df["seats"].apply(
            lambda v: str(int(v)) if pd.notna(v) and str(v).strip() != "" else np.nan
        )

    for col in ("fuel", "seller_type", "transmission", "owner"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df
