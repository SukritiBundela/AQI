import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
from pathlib import Path

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.family"] = "DejaVu Sans"
 
BASE      = Path(__file__).parent.parent
DATA_PATH = BASE / "data/processed/india_aqi_processed.csv"
ASSETS_DIR = BASE / "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)
 
# LOAD 
df = pd.read_csv(DATA_PATH)
 
date_col = "record_date" if "record_date" in df.columns else "date"
df["record_date"] = pd.to_datetime(df[date_col], errors="coerce")
 
city_col = "city" if "city" in df.columns else "city_name"
 
print("=== DATASET OVERVIEW ===")
print(f"Shape        : {df.shape}")
print(f"Cities       : {df[city_col].nunique()} — {sorted(df[city_col].unique())}")
print(f"Date range   : {df['record_date'].min().date()} → {df['record_date'].max().date()}")
print(f"\nMissing values:\n{df[['pm25','pm10','no2','so2','aqi_overall']].isnull().sum()}")
print(f"\nAQI Category Distribution:\n{df['aqi_category'].value_counts()}")
 
 
# CHART 1: Average AQI by City 
city_avg = (
    df.groupby(city_col)["aqi_overall"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)
city_avg.columns = ["city", "aqi_overall"]
 
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(
    city_avg["city"], city_avg["aqi_overall"],
    color=sns.color_palette("YlOrRd", len(city_avg))
)
ax.axvline(200, color="red",    linestyle="--", linewidth=1.2, label="Poor threshold (200)")
ax.axvline(100, color="orange", linestyle="--", linewidth=1.2, label="Moderate threshold (100)")
for bar, val in zip(bars, city_avg["aqi_overall"]):
    ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}", va="center", fontsize=9)
ax.set_xlabel("Average AQI", fontsize=12)
ax.set_title("Average AQI by Indian City", fontsize=15, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart1_avg_aqi_by_city.png")
plt.close()
print("Saved chart1_avg_aqi_by_city.png")
 
 
# CHART 2: Seasonal PM2.5 Trend 
season_order = ["Winter", "Spring", "Monsoon", "Post-Monsoon"]
top_cities   = city_avg.head(6)["city"].tolist()
 
season_df = (
    df[df[city_col].isin(top_cities)]
    .groupby([city_col, "season"])["pm25"]
    .mean()
    .reset_index()
)
season_df.columns = ["city", "season", "pm25"]
 
available_seasons = [s for s in season_order if s in season_df["season"].unique()]
season_df["season"] = pd.Categorical(season_df["season"], categories=available_seasons, ordered=True)
season_df = season_df.sort_values("season").dropna(subset=["pm25"])
 
fig, ax = plt.subplots(figsize=(11, 6))
for city in top_cities:
    sub = season_df[season_df["city"] == city]
    if sub.empty or sub["pm25"].isna().all():
        continue
    ax.plot(sub["season"].astype(str), sub["pm25"], marker="o", linewidth=2, label=city)
 
ax.axhline(60, color="red", linestyle="--", alpha=0.7, label="CPCB Moderate threshold (60)")
ax.set_title("Seasonal PM2.5 Levels — Top 6 Most Polluted Cities", fontsize=14, fontweight="bold")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_xlabel("Season")
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart2_seasonal_pm25.png")
plt.close()
print("Saved chart2_seasonal_pm25.png")
 
 
# CHART 3: AQI Category Distribution (Stacked Bar) 
cat_order  = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
cat_colors = ["#2ecc71", "#a8e063", "#f39c12", "#e74c3c", "#9b59b6", "#2c3e50"]
 
cat_pivot = df.groupby([city_col, "aqi_category"]).size().unstack(fill_value=0)
for c in cat_order:
    if c not in cat_pivot.columns:
        cat_pivot[c] = 0
cat_pivot = cat_pivot[cat_order]
cat_pct   = cat_pivot.div(cat_pivot.sum(axis=1), axis=0) * 100
cat_pct.index.name = "city"
 
fig, ax = plt.subplots(figsize=(13, 7))
cat_pct.sort_values("Good").plot(
    kind="barh", stacked=True, ax=ax, color=cat_colors, width=0.75
)
ax.set_title("AQI Category Distribution by City (% of Days)", fontsize=14, fontweight="bold")
ax.set_xlabel("% of Recorded Days")
ax.set_ylabel("")
ax.legend(title="AQI Category", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
ax.xaxis.set_major_formatter(mticker.PercentFormatter())
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart3_aqi_category_dist.png")
plt.close()
print("Saved chart3_aqi_category_dist.png")
 
 
# CHART 4: PM2.5 vs NO2 Scatter 
scatter_df = df[["pm25", "no2", "risk_score"]].dropna()
 
fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(
    scatter_df["pm25"], scatter_df["no2"],
    c=scatter_df["risk_score"], cmap="RdYlGn_r",
    alpha=0.5, s=20, vmin=0, vmax=5
)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Risk Score (0=Good → 5=Severe)")
cbar.set_ticks(range(6))
ax.set_xlabel("PM2.5 (µg/m³)")
ax.set_ylabel("NO₂ (µg/m³)")
ax.set_title("PM2.5 vs NO₂ — Identifying Pollution Sources", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart4_pm25_vs_no2.png")
plt.close()
print("Saved chart4_pm25_vs_no2.png")
 
 
# CHART 5: Correlation Heatmap 
corr_cols = ["pm25", "pm10", "no2", "so2", "co", "o3", "aqi_overall"]
corr_cols = [c for c in corr_cols if c in df.columns and df[c].std() > 0]
corr = df[corr_cols].corr()
 
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, square=True, linewidths=0.5, ax=ax,
    mask=np.zeros_like(corr, dtype=bool)   
)
ax.set_title("Pollutant Correlation Matrix", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart5_correlation_heatmap.png")
plt.close()
print("Saved chart5_correlation_heatmap.png")
 
 
# CHART 6: AQI Distribution Box Plot by City 
fig, ax = plt.subplots(figsize=(13, 6))
city_order = city_avg["city"].tolist()   
plot_data  = [df[df[city_col] == c]["aqi_overall"].dropna().values for c in city_order]
 
bp = ax.boxplot(plot_data, tick_labels=city_order, patch_artist=True, notch=False)
colors = sns.color_palette("YlOrRd", len(city_order))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
 
ax.axhline(200, color="red",    linestyle="--", linewidth=1, alpha=0.7, label="Poor (200)")
ax.axhline(100, color="orange", linestyle="--", linewidth=1, alpha=0.7, label="Moderate (100)")
ax.set_ylabel("AQI Overall")
ax.set_title("AQI Distribution by City", fontsize=14, fontweight="bold")
ax.legend(fontsize=9)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/chart6_aqi_boxplot_by_city.png")
plt.close()
print("Saved chart6_aqi_boxplot_by_city.png")
 
 
print("\n All 6 charts saved to assets/")
 