import pandas as pd
import numpy as np
import os

RAW_PATH = "data/raw/india_aqi_raw_combined.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)


# AQI BREAKPOINTS (India CPCB Standard) 

PM25_BREAKPOINTS = [
    (0.0,   30.0,   0,  50),
    (30.0,  60.0,  51, 100),
    (60.0,  90.0, 101, 200),
    (90.0, 120.0, 201, 300),
    (120.0,250.0, 301, 400),
    (250.0,500.0, 401, 500),
]

PM10_BREAKPOINTS = [
    (0,    50,    0,  50),
    (50,  100,   51, 100),
    (100, 250,  101, 200),
    (250, 350,  201, 300),
    (350, 430,  301, 400),
    (430, 600,  401, 500),
]

NO2_BREAKPOINTS = [
    (0,    40,    0,  50),
    (40,   80,   51, 100),
    (80,  180,  101, 200),
    (180, 280,  201, 300),
    (280, 400,  301, 400),
    (400, 800,  401, 500),
]

SO2_BREAKPOINTS = [
    (0,    40,    0,  50),
    (40,   80,   51, 100),
    (80,  380,  101, 200),
    (380, 800,  201, 300),
    (800, 1600,  301, 400),
    (1600,2100, 401, 500),
]

O3_BREAKPOINTS = [
    (0,    50,    0,  50),
    (50,  100,   51, 100),
    (100, 168,  101, 200),
    (168, 208,  201, 300),
    (208, 748,  301, 400),
    (748, 1000, 401, 500),
]

CO_BREAKPOINTS = [
    (0,     1000,   0,  50),
    (1000,  2000,  51, 100),
    (2000, 10000, 101, 200),
    (10000,17000, 201, 300),
    (17000,34000, 301, 400),
    (34000,50000, 401, 500),
]

POLLUTANT_BREAKPOINTS = {
    "pm25": PM25_BREAKPOINTS,
    "pm10": PM10_BREAKPOINTS,
    "no2":  NO2_BREAKPOINTS,
    "so2":  SO2_BREAKPOINTS,
    "o3":   O3_BREAKPOINTS,
    "co":   CO_BREAKPOINTS,
}


#  AQI HELPERS 

def compute_aqi_subindex(concentration: float, breakpoints: list) -> float:
    if pd.isna(concentration) or concentration < 0:
        return np.nan
    for (clo, chi, ilo, ihi) in breakpoints:
        if clo <= concentration <= chi:
            return ((ihi - ilo) / (chi - clo)) * (concentration - clo) + ilo
    return 500.0


def aqi_category(aqi: float) -> str:
    if pd.isna(aqi): return "Unknown"
    if aqi <= 50:    return "Good"
    if aqi <= 100:   return "Satisfactory"
    if aqi <= 200:   return "Moderate"
    if aqi <= 300:   return "Poor"
    if aqi <= 400:   return "Very Poor"
    return "Severe"


def health_advisory(aqi: float) -> str:
    if pd.isna(aqi): return "No Data"
    if aqi <= 50:    return "Minimal Impact"
    if aqi <= 100:   return "Minor breathing discomfort to sensitive people"
    if aqi <= 200:   return "Breathing discomfort to people with lung/heart disease"
    if aqi <= 300:   return "Breathing discomfort to most people on prolonged exposure"
    if aqi <= 400:   return "Respiratory illness on prolonged exposure"
    return "Affects healthy people; serious health impacts on sensitive groups"


# PIPELINE 

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("Step 1: Basic cleaning...")
    df = df.copy()

    df = df.dropna(subset=["value", "pollutant"])
    df = df[df["value"] >= 0]

    df = df[df["pollutant"].isin(POLLUTANT_BREAKPOINTS.keys())]

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)

    null_ts = df["timestamp_utc"].isna().sum()
    if null_ts > 0:
        print(f"  Warning: {null_ts} rows have unparseable timestamps — using today as fallback")
        fallback = pd.Timestamp("today", tz="UTC").normalize()
        df["timestamp_utc"] = df["timestamp_utc"].fillna(fallback)

    df["date"]   = df["timestamp_utc"].dt.strftime("%Y-%m-%d")
    df["hour"]   = df["timestamp_utc"].dt.hour
    df["month"]  = df["timestamp_utc"].dt.month
    df["year"]   = df["timestamp_utc"].dt.year
    df["season"] = df["month"].map({
        12: "Winter", 1: "Winter",  2: "Winter",
        3:  "Spring", 4: "Spring",  5: "Spring",
        6:  "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
        10: "Post-Monsoon", 11: "Post-Monsoon"
    })

    def remove_outliers(g):
        if len(g) < 4:
            return g
        std = g["value"].std()
        if std == 0 or pd.isna(std):
            return g
        return g[np.abs(g["value"] - g["value"].mean()) <= 3 * std]

    cleaned_parts = []
    for pollutant_name, group in df.groupby("pollutant", sort=False):
        cleaned_parts.append(remove_outliers(group))
    df = pd.concat(cleaned_parts, ignore_index=True)

    print(f"  Rows after cleaning: {len(df)}")
    print(f"  Columns after cleaning: {list(df.columns)}")
    return df

def compute_daily_averages(df: pd.DataFrame) -> pd.DataFrame:
    print("Step 2: Computing daily averages per station...")

    for col in ["pollutant", "value", "date"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}'. Got: {list(df.columns)}")

    optional = ["city", "station_name", "location_id", "latitude", "longitude",
                "month", "year", "season"]
    group_cols = ["pollutant", "date"] + [c for c in optional if c in df.columns]

    daily = df.groupby(group_cols, as_index=False)["value"].mean()
    daily.rename(columns={"value": "daily_avg"}, inplace=True)

    print(f"  Daily shape: {daily.shape}")
    print(f"  Daily columns: {list(daily.columns)}")
    return daily


def pivot_pollutants(daily: pd.DataFrame) -> pd.DataFrame:
    print("Step 3: Pivoting pollutants to columns...")

    if "pollutant" not in daily.columns or "daily_avg" not in daily.columns:
        raise ValueError(
            f"Daily dataframe missing required columns. Got: {list(daily.columns)}"
        )

    index_cols = ["city", "station_name", "location_id", "latitude", "longitude",
                  "date", "month", "year", "season"]
    index_cols = [c for c in index_cols if c in daily.columns]

    pivot = daily.pivot_table(
        index=index_cols,
        columns="pollutant",
        values="daily_avg",
        aggfunc="mean"
    ).reset_index()
    pivot.columns.name = None

    for col in POLLUTANT_BREAKPOINTS.keys():
        if col not in pivot.columns:
            pivot[col] = np.nan

    print(f"  Pivot shape: {pivot.shape}")
    return pivot


def add_aqi_and_risk(pivot: pd.DataFrame) -> pd.DataFrame:
    print("Step 4: Computing AQI sub-indices for all pollutants...")

    subindex_cols = []
    for pollutant, bp in POLLUTANT_BREAKPOINTS.items():
        if pollutant in pivot.columns:
            col = f"aqi_{pollutant}"
            pivot[col] = pivot[pollutant].apply(lambda x: compute_aqi_subindex(x, bp))
            subindex_cols.append(col)

    pivot["aqi_overall"] = pivot[subindex_cols].max(axis=1) if subindex_cols else np.nan

    pivot["aqi_category"]    = pivot["aqi_overall"].apply(aqi_category)
    pivot["health_advisory"] = pivot["aqi_overall"].apply(health_advisory)

    risk_map = {
        "Good": 0, "Satisfactory": 1, "Moderate": 2,
        "Poor": 3, "Very Poor": 4,    "Severe": 5, "Unknown": -1
    }
    pivot["risk_score"] = pivot["aqi_category"].map(risk_map)

    return pivot


def add_city_tier(df: pd.DataFrame) -> pd.DataFrame:
    city_col = "city" if "city" in df.columns else "city_name"
    tier1 = {"Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru",
             "Hyderabad", "Ahmedabad"}
    df["city_tier"] = df[city_col].apply(lambda c: "Tier 1" if c in tier1 else "Tier 2")
    return df



def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Raw data not found at '{RAW_PATH}'. Run 01_collect_aqi_data.py first."
        )

    print("Loading raw data...")
    df = pd.read_csv(RAW_PATH)
    print(f"Raw records loaded : {len(df)}")
    print(f"Columns            : {list(df.columns)}")
    print(f"Pollutants found   : {df['pollutant'].unique().tolist() if 'pollutant' in df.columns else 'N/A'}")
    print(f"Cities found       : {df['city'].unique().tolist() if 'city' in df.columns else 'N/A'}\n")

    if len(df) == 0:
        print(" Raw CSV is empty. Check 01_collect_aqi_data.py output.")
        return

    df = clean_data(df)
    if len(df) == 0:
        print(" No data left after cleaning.")
        return

    daily = compute_daily_averages(df)
    pivot = pivot_pollutants(daily)
    pivot = add_aqi_and_risk(pivot)
    pivot = add_city_tier(pivot)

    out_path = f"{OUT_DIR}/india_aqi_processed.csv"
    pivot.to_csv(out_path, index=False)

    print(f"\n Saved: {out_path}")
    print(f"   Shape: {pivot.shape}")
    print(f"\nAQI Category Distribution:\n{pivot['aqi_category'].value_counts()}")
    print(f"\nCity Summary (mean AQI):\n{pivot.groupby('city')['aqi_overall'].mean().round(1).sort_values(ascending=False)}")


if __name__ == "__main__":
    main()