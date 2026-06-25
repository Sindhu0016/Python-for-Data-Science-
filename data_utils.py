"""Utilities for loading and harmonizing EPA Green Vehicle Guide data (2008-2018)."""

from pathlib import Path

import pandas as pd

YEARS = list(range(2008, 2019))

# Columns shared across all years after harmonization.
COMMON_COLUMNS = [
    "Model",
    "Displ",
    "Cyl",
    "Trans",
    "Drive",
    "Fuel",
    "Cert Region",
    "Stnd",
    "Stnd Description",
    "Underhood ID",
    "Veh Class",
    "Air Pollution Score",
    "City MPG",
    "Hwy MPG",
    "Cmb MPG",
    "Greenhouse Gas Score",
    "SmartWay",
    "Comb CO2",
]

ALTERNATIVE_FUELS = {
    "Electricity",
    "Ethanol/Gas",
    "Hydrogen",
    "Gasoline/Electricity",
    "Diesel",
    "Compressed Natural Gas (CNG)",
    "Liquefied Natural Gas (LNG)",
    "Natural Gas",
}


def _normalize_cyl(value):
    if pd.isna(value):
        return value
    text = str(value).strip()
    if text.startswith("("):
        digits = "".join(ch for ch in text if ch.isdigit())
        return int(digits) if digits else value
    try:
        return int(float(text))
    except ValueError:
        return value


def _normalize_smartway(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip().lower()
    if text in {"yes", "elite"}:
        return 1
    if text == "no":
        return 0
    return pd.NA


def load_year(year: int, data_dir: Path) -> pd.DataFrame:
    """Load and lightly clean one model-year Green Vehicle Guide file."""
    path = data_dir / f"green_guide_{year}.txt"
    df = pd.read_csv(path, sep="\t", encoding="latin-1")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    if "Sales Area" in df.columns:
        df = df.rename(columns={"Sales Area": "Cert Region"})

    for col in COMMON_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[COMMON_COLUMNS].copy()
    df["Year"] = year

    df["Cyl"] = df["Cyl"].apply(_normalize_cyl)
    df["SmartWay"] = df["SmartWay"].apply(_normalize_smartway)

    numeric_cols = [
        "Displ",
        "Cyl",
        "Air Pollution Score",
        "City MPG",
        "Hwy MPG",
        "Cmb MPG",
        "Greenhouse Gas Score",
        "Comb CO2",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_all_years(data_dir: Path) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Return per-year dict and vertically merged dataframe."""
    yearly = {year: load_year(year, data_dir) for year in YEARS}
    merged = pd.concat(yearly.values(), ignore_index=True)
    return yearly, merged


def is_alternative_fuel(fuel: str) -> bool:
    if pd.isna(fuel):
        return False
    return str(fuel).strip() in ALTERNATIVE_FUELS
