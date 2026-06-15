import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import joblib
from pathlib import Path


st.set_page_config(
    page_title="India Air Quality Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ── CSS ───────────────────────────────────────────────────────────────────────

def load_css(filename: str) -> str:
    css_path = Path(__file__).parent / filename
    css_content = css_path.read_text(encoding="utf-8")
    return "<style>" + css_content + "</style>"


def build_css_variables() -> str:
    tokens = """
        --bg-page:           #F8FAFC;
        --bg-gradient:       linear-gradient(135deg, #F8FAFC, #EEF2FF);
        --bg-card:           #FFFFFF;
        --bg-card-alt:       #F5F3FF;
        --bg-input:          #FFFFFF;

        --border-subtle:     #E2E8F0;
        --border-strong:     #CBD5E1;

        --tx-primary:        #0F172A;
        --tx-secondary:      #475569;
        --tx-muted:          #64748B;
        --tx-inverse:        #FFFFFF;

        --accent:            #7C3AED;
        --accent-gradient:   linear-gradient(135deg, #6D28D9, #9333EA);

        --good-border:       #16A34A;
        --good-bg:           #F0FDF4;
        --good-text:         #15803D;

        --warn-border:       #D97706;
        --warn-bg:           #FFFBEB;
        --warn-text:         #92400E;

        --alert-border:      #DC2626;
        --alert-bg:          #FEF2F2;
        --alert-text:        #991B1B;

        --info-border:       #7C3AED;
        --info-bg:           #F5F3FF;
        --info-text:         #6D28D9;

        --winner-bg:         #F0FDF4;
        --winner-border:     #16A34A;
        --loser-bg:          #FEF2F2;
        --loser-border:      #DC2626;

        --badge-low-bg:      #DCFCE7;
        --badge-low-tx:      #15803D;
        --badge-mod-bg:      #FEF3C7;
        --badge-mod-tx:      #92400E;
        --badge-hi-bg:       #FEE2E2;
        --badge-hi-tx:       #991B1B;

        --tag-neu-bg:        #F1F5F9;
        --tag-neu-tx:        #64748B;

        --divider:           #E2E8F0;

        --metric-bg:         #FFFFFF;
        --metric-border:     #E2E8F0;
        --metric-shadow:     0 1px 3px rgba(0,0,0,0.05), 0 10px 25px rgba(0,0,0,0.05);
        --metric-num:        #0F172A;
        --metric-label:      #64748B;
        --metric-delta-pos:  #16A34A;
        --metric-delta-neg:  #DC2626;

        --sb-bg:             linear-gradient(180deg, #2E1065, #4C1D95);
        --sb-border:         #E2E8F0;

        --chart-text:        #475569;
        --chart-muted:       #64748B;
        --chart-grid:        #E2E8F0;
        --chart-spine:       #E2E8F0;
        --chart-label-num:   #0F172A;
    """

    extra = """
        [data-testid="stAppViewContainer"] { background: transparent !important; }
        header[data-testid="stHeader"] {
            background: #FFFFFF !important;
            border-bottom: 1px solid #E2E8F0 !important;
        }
        section[data-testid="stSidebar"][aria-expanded="false"] {
            display: none !important; width: 0 !important;
        }
        [data-testid="stSidebarCollapsedControl"] { display: none !important; }
        .stRadio [role="radio"][aria-checked="true"] {
            border-color: #7C3AED !important;
            background-color: #7C3AED !important;
        }
    """
    return f"<style>:root {{ {tokens} }} {extra}</style>"


st.markdown(build_css_variables(), unsafe_allow_html=True)
st.markdown(load_css("styles.css"), unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
    <div class="app-header-title">INDIA AIR QUALITY</div>
</div>
""", unsafe_allow_html=True)


# ── CHART THEME ───────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":  "#FFFFFF",
    "axes.facecolor":    "#FFFFFF",
    "axes.edgecolor":    "#E2E8F0",
    "axes.labelcolor":   "#475569",
    "xtick.color":       "#475569",
    "ytick.color":       "#475569",
    "text.color":        "#0F172A",
    "grid.color":        "#E2E8F0",
    "legend.facecolor":  "#FFFFFF",
    "legend.edgecolor":  "#E2E8F0",
    "legend.labelcolor": "#475569",
})

CHART_TEXT   = "#475569"
CHART_MUTED  = "#64748B"
CHART_GRID   = "#E2E8F0"
CHART_SPINE  = "#E2E8F0"
CHART_NUMCOL = "#0F172A"
CHART_BG     = "#FFFFFF"


# ── PATHS ─────────────────────────────────────────────────────────────────────

BASE          = Path(__file__).parent.parent
DATA_PATH     = BASE / "data/processed/india_aqi_processed.csv"
MODEL_PATH    = BASE / "models/aqi_model.pkl"
ENCODER_PATH  = BASE / "models/label_encoder.pkl"
FEATURES_PATH = BASE / "models/feature_cols.pkl"


# ── DATA ──────────────────────────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    date_col = "record_date" if "record_date" in df.columns else "date"
    df["record_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["year"] = df["record_date"].dt.year
    return df


df       = load_data()
city_col = "city" if "city" in df.columns else "city_name"


# ── CONSTANTS ─────────────────────────────────────────────────────────────────

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]

AQI_COLORS = {
    "Good":         "#22C55E",
    "Satisfactory": "#84CC16",
    "Moderate":     "#F59E0B",
    "Poor":         "#F97316",
    "Very Poor":    "#EF4444",
    "Severe":       "#7C3AED",
}
CAT_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

AQI_ADVICE = {
    "Good":         "Air is clean. All outdoor activities are safe.",
    "Satisfactory": "Air is mostly clean. No significant risk for the general population.",
    "Moderate":     "Acceptable quality. Sensitive groups may experience mild discomfort outdoors.",
    "Poor":         "Unhealthy for most people. Limit outdoor exposure, especially for children and the elderly.",
    "Very Poor":    "Significantly unhealthy. Avoid outdoor activities; keep windows closed.",
    "Severe":       "Hazardous. Stay indoors, seal windows, and avoid all outdoor activity.",
}

PRESETS = {
    "Clean Day":    {"pm25": 12.0,  "pm10": 25.0,  "no2": 15.0, "so2": 5.0,  "co": 200.0,  "o3": 20.0},
    "Average Day":  {"pm25": 55.0,  "pm10": 90.0,  "no2": 35.0, "so2": 18.0, "co": 500.0,  "o3": 30.0},
    "Polluted Day": {"pm25": 150.0, "pm10": 250.0, "no2": 80.0, "so2": 50.0, "co": 2000.0, "o3": 50.0},
}

POLLUTANT_LABELS = {
    "pm25": "PM2.5 — Fine Particles",
    "pm10": "PM10 — Coarse Dust",
    "no2":  "NO₂ — Traffic Pollution",
    "so2":  "SO₂ — Industrial Smoke",
    "co":   "CO — Carbon Monoxide",
    "o3":   "O₃ — Ground-Level Ozone",
}

FEATURE_DISPLAY = {
    **{f"{p}_lag1":  f"{POLLUTANT_LABELS[p]} (yesterday)"      for p in POLLUTANTS},
    **{f"{p}_lag2":  f"{POLLUTANT_LABELS[p]} (2 days ago)"     for p in POLLUTANTS},
    **{f"{p}_roll3": f"{POLLUTANT_LABELS[p]} (3-day avg)"      for p in POLLUTANTS},
    **{f"{p}_roll7": f"{POLLUTANT_LABELS[p]} (7-day avg)"      for p in POLLUTANTS},
    "aqi_lag1":    "AQI Score (yesterday)",
    "aqi_lag2":    "AQI Score (2 days ago)",
    "aqi_roll3":   "AQI Score (3-day avg)",
    "aqi_delta":   "AQI Trend (yesterday vs day before)",
    "day_of_week": "Day of Week",
    "month":       "Month",
}

SEASON_ORDER   = ["Winter", "Spring", "Monsoon", "Post-Monsoon"]
SAFE_THRESHOLD = 50


# ── HELPERS ───────────────────────────────────────────────────────────────────

def style_ax(ax, grid_axis="x"):
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(CHART_SPINE)
    ax.tick_params(colors=CHART_TEXT, labelsize=9.5)
    ax.set_xlabel(ax.get_xlabel(), color=CHART_MUTED, fontsize=10)
    ax.set_ylabel(ax.get_ylabel(), color=CHART_MUTED, fontsize=10)
    if grid_axis == "x":
        ax.xaxis.grid(True, linestyle="--", alpha=0.4, color=CHART_GRID)
        ax.yaxis.grid(False)
    else:
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=CHART_GRID)
        ax.xaxis.grid(False)
    ax.set_facecolor("none")
    ax.set_axisbelow(True)


def make_fig(*args, **kwargs):
    return plt.subplots(*args, facecolor="none", **kwargs)


def aqi_color(v: float) -> str:
    if v > 300: return AQI_COLORS["Severe"]
    if v > 200: return AQI_COLORS["Very Poor"]
    if v > 100: return AQI_COLORS["Poor"]
    if v > 50:  return AQI_COLORS["Moderate"]
    if v > 25:  return AQI_COLORS["Satisfactory"]
    return AQI_COLORS["Good"]


def aqi_label(v: float) -> str:
    if v > 300: return "Severe"
    if v > 200: return "Very Poor"
    if v > 100: return "Poor"
    if v > 50:  return "Moderate"
    if v > 25:  return "Satisfactory"
    return "Good"


def build_forecast_features(
    yesterday: dict,
    two_days_ago: dict,
    aqi_yesterday: float,
    aqi_two_days_ago: float,
) -> pd.DataFrame:
    today = pd.Timestamp.today()
    row = {}

    for p in POLLUTANTS:
        v1 = yesterday.get(p, np.nan)
        v2 = two_days_ago.get(p, v1 * 0.95 if not np.isnan(v1) else np.nan)
        row[f"{p}_lag1"]  = v1
        row[f"{p}_lag2"]  = v2
        row[f"{p}_roll3"] = np.nanmean([v1, v2])
        row[f"{p}_roll7"] = np.nanmean([v1, v2])

    row["aqi_lag1"]    = aqi_yesterday
    row["aqi_lag2"]    = aqi_two_days_ago
    row["aqi_roll3"]   = np.nanmean([aqi_yesterday, aqi_two_days_ago])
    row["aqi_delta"]   = aqi_yesterday - aqi_two_days_ago
    row["day_of_week"] = (today.dayofweek + 1) % 7
    row["month"]       = today.month

    return pd.DataFrame([row])


def confidence_label(top_proba: float) -> tuple[str, str]:
    """Convert top-class probability into a plain-English confidence level and icon."""
    if top_proba >= 0.70:
        return "High confidence", "✅"
    elif top_proba >= 0.45:
        return "Moderate confidence", "🟡"
    else:
        return "Low confidence — conditions are borderline", "⚠️"


# ── SIDEBAR ───────────────────────────────────────────────────────────────────

st.sidebar.markdown("---")

all_cities      = sorted(df[city_col].dropna().unique())
selected_cities = st.sidebar.multiselect("Cities", all_cities, default=all_cities)

avail_seasons    = [s for s in SEASON_ORDER if s in df["season"].unique()]
selected_seasons = st.sidebar.multiselect("Seasons", avail_seasons, default=avail_seasons)

year_min = int(df["year"].min())
year_max = int(df["year"].max())
if year_min == year_max:
    year_max = year_min + 1
selected_years = st.sidebar.slider("Year range", year_min, year_max, (year_min, year_max))

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["Air Quality Summary", "Compare Cities", "Air Quality by Season", "Forecast Tomorrow's AQI"],
)

mask = (
    df[city_col].isin(selected_cities) &
    df["season"].isin(selected_seasons) &
    df["year"].between(*selected_years)
)
fdf = df[mask].copy()

if fdf.empty:
    st.warning("No data matches the current filters. Adjust your selections to continue.")
    st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — AIR QUALITY SUMMARY
# ════════════════════════════════════════════════════════════════════════════════

if page == "Air Quality Summary":
    st.title("Air Quality Summary")
    st.caption("Overall air quality across selected cities and period.")
    st.markdown("---")

    city_avg   = fdf.groupby(city_col)["aqi_overall"].mean()
    avg_aqs    = fdf["aqi_overall"].mean()
    worst_city = city_avg.idxmax()
    best_city  = city_avg.idxmin()
    top_cat    = fdf["aqi_category"].mode()[0] if not fdf["aqi_category"].mode().empty else "N/A"

    current_year = selected_years[1]
    prev_year    = current_year - 1
    prev_df = df[
        df[city_col].isin(selected_cities) &
        df["season"].isin(selected_seasons) &
        (df["year"] == prev_year)
    ]
    has_prev  = not prev_df.empty
    prev_avg  = prev_df["aqi_overall"].mean() if has_prev else None
    delta_val = (avg_aqs - prev_avg) if has_prev else None
    delta_str = f"{delta_val:+.0f} vs {prev_year}" if delta_val is not None else None

    c1, c2, c3, c4 = st.columns(4, gap="small")
    if delta_str:
        c1.metric("Avg AQI Score", f"{avg_aqs:.0f}", delta=delta_str,
                  delta_color="inverse", help="Lower = cleaner. Green delta = improvement.")
    else:
        c1.metric("Avg AQI Score", f"{avg_aqs:.0f}")
    c2.metric("Dominant Condition", top_cat)
    c3.metric("Cleanest City",      best_city,  delta=f"Avg {city_avg.min():.0f}", delta_color="off")
    c4.metric("Most Polluted City", worst_city, delta=f"Avg {city_avg.max():.0f}", delta_color="off")

    st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Key Findings</p>', unsafe_allow_html=True)

    pct_above = (fdf["aqi_overall"] > SAFE_THRESHOLD).mean() * 100
    pct_clean = fdf["aqi_category"].isin(["Good", "Satisfactory"]).mean() * 100
    worst_gap = round(city_avg.max() / SAFE_THRESHOLD * 100 - 100)

    cond_cls = "alert" if top_cat in ("Poor", "Very Poor", "Severe") else \
               "warn"  if top_cat == "Moderate" else "good"
    st.markdown(
        f'<div class="iq-card {cond_cls}"><strong>Overall condition is {top_cat}.</strong> '
        f'{pct_above:.0f}% of days exceeded the safe threshold (AQI &gt; {SAFE_THRESHOLD}). '
        f'{AQI_ADVICE.get(top_cat, "")}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="iq-card warn"><strong>{worst_city} has the largest pollution gap.</strong> '
        f'Its average AQI sits {worst_gap}% above the safe threshold — '
        f'highest among all selected cities.</div>', unsafe_allow_html=True)

    clean_cls = "good" if pct_clean > 50 else "alert"
    clean_msg = "More than half of days were recorded as Good or Satisfactory." \
        if pct_clean > 50 else \
        "Fewer than half of all days fell in the clean range — a sustained concern."
    st.markdown(
        f'<div class="iq-card {clean_cls}"><strong>{pct_clean:.0f}% of days qualify as clean.</strong> '
        f'{clean_msg}</div>', unsafe_allow_html=True)

    st.markdown("---")
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.subheader("Which cities need the most attention?")
        st.caption("Lower score = cleaner air. Color reflects AQI severity.")

        ranked = city_avg.sort_values(ascending=True)
        colors = [aqi_color(v) for v in ranked.values]

        fig, ax = make_fig(figsize=(7, max(3.5, len(ranked) * 0.56)))
        bars = ax.barh(ranked.index, ranked.values, color=colors, height=0.52)
        for bar, val in zip(bars, ranked.values):
            ax.text(val + ranked.max() * 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", ha="left",
                    fontsize=10, fontweight="700", color=CHART_NUMCOL)
        ax.set_xlim(0, ranked.max() * 1.22)
        ax.set_xlabel("Average AQI Score")
        style_ax(ax)
        plt.tight_layout(pad=1.2)
        st.pyplot(fig, transparent=True)
        plt.close()

    with col_right:
        st.subheader("Worst recorded days")
        st.caption("Peak pollution events across selected filters.")

        dcol = "record_date" if "record_date" in fdf.columns else "date"
        top5 = (fdf.sort_values("aqi_overall", ascending=False)
                   .head(5)[[dcol, city_col, "aqi_overall"]].copy())
        top5[dcol] = pd.to_datetime(top5[dcol]).dt.strftime("%d %b %Y")
        top5 = top5.rename(columns={dcol: "Date", city_col: "City", "aqi_overall": "AQI Score"})
        top5.index = range(1, len(top5) + 1)
        st.dataframe(top5, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — COMPARE CITIES
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Compare Cities":
    st.title("Compare Cities")
    st.caption("Head-to-head air quality performance across all selected cities.")
    st.markdown("---")

    city_avg   = fdf.groupby(city_col)["aqi_overall"].mean().sort_values(ascending=True)
    best_name  = city_avg.idxmin()
    worst_name = city_avg.idxmax()

    wl1, wl2 = st.columns(2, gap="medium")
    with wl1:
        st.markdown(
            f"""<div class="city-card winner">
                <div class="card-eyebrow">✦ Cleanest City</div>
                <div class="card-name">{best_name}</div>
                <div class="card-meta">Avg AQI {city_avg.min():.0f} &nbsp;·&nbsp; {aqi_label(city_avg.min())}</div>
            </div>""", unsafe_allow_html=True)
    with wl2:
        st.markdown(
            f"""<div class="city-card loser">
                <div class="card-eyebrow">⚠ Most Polluted City</div>
                <div class="card-name">{worst_name}</div>
                <div class="card-meta">Avg AQI {city_avg.max():.0f} &nbsp;·&nbsp; {aqi_label(city_avg.max())}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("What proportion of days were clean vs. polluted?")
    st.caption("Cities ordered cleanest to worst. More green = more consistently clean air.")

    cat_pivot = fdf.groupby([city_col, "aqi_category"]).size().unstack(fill_value=0)
    for c in CAT_ORDER:
        if c not in cat_pivot.columns:
            cat_pivot[c] = 0
    cat_pivot = cat_pivot[CAT_ORDER]
    cat_pct   = cat_pivot.div(cat_pivot.sum(axis=1), axis=0) * 100
    cat_pct   = cat_pct.reindex(city_avg.index)

    fig, ax = make_fig(figsize=(11, max(4, len(cat_pct) * 0.65)))
    cat_pct.plot(kind="barh", stacked=True, ax=ax,
                 color=[AQI_COLORS[c] for c in CAT_ORDER], width=0.55, legend=False)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("Share of Days (%)")
    style_ax(ax)
    legend_patches = [mpatches.Patch(color=AQI_COLORS[c], label=c)
                      for c in CAT_ORDER if c in cat_pivot.columns and cat_pivot[c].sum() > 0]
    ax.legend(handles=legend_patches, title="Condition",
              bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=9, title_fontsize=9, frameon=False)
    plt.tight_layout(pad=1.2)
    st.pyplot(fig, transparent=True)
    plt.close()

    st.markdown("---")
    st.subheader("Full city ranking")

    ranking_df = (city_avg.reset_index()
                  .rename(columns={city_col: "City", "aqi_overall": "Avg AQI Score"}))
    ranking_df["Avg AQI Score"] = ranking_df["Avg AQI Score"].round(0).astype(int)
    ranking_df["Condition"]     = ranking_df["Avg AQI Score"].apply(aqi_label)
    ranking_df.index = range(1, len(ranking_df) + 1)
    st.dataframe(ranking_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3 — AIR QUALITY BY SEASON
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Air Quality by Season":
    st.title("Air Quality by Season")
    st.caption("Seasonal pollution patterns and long-term city trends.")
    st.markdown("---")

    avail = [s for s in SEASON_ORDER if s in fdf["season"].unique()]

    st.subheader("Which season drives the worst air quality?")
    st.caption("Each line is one city. Peaks above the dashed line signal unsafe levels.")

    season_city = fdf.groupby([city_col, "season"])["aqi_overall"].mean().reset_index()
    season_city["season"] = pd.Categorical(season_city["season"], categories=avail, ordered=True)
    season_city = season_city.sort_values("season")

    palette         = plt.colormaps["tab10"]
    all_cities_plot = sorted(fdf[city_col].unique())

    fig, ax = make_fig(figsize=(10, 5))
    for i, city in enumerate(all_cities_plot):
        sub = season_city[season_city[city_col] == city].dropna(subset=["aqi_overall"])
        if sub.empty:
            continue
        ax.plot(sub["season"].astype(str), sub["aqi_overall"],
                marker="o", linewidth=2.5, markersize=6,
                color=palette(i), label=city)

    ax.axhline(100, color="#EF4444", linestyle="--", linewidth=1.4,
               alpha=0.7, label="Unsafe threshold (100)")
    ax.set_ylabel("Average AQI Score")
    ax.set_xlabel("Season")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=9, title="City", title_fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(CHART_SPINE)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=CHART_GRID)
    ax.set_facecolor("none")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5, colors=CHART_TEXT)
    plt.tight_layout(pad=1.2)
    st.pyplot(fig, transparent=True)
    plt.close()

    st.markdown("---")
    st.subheader("Is air quality improving or worsening over time?")
    st.caption("Year-over-year trend for a single city.")

    selected_city = st.selectbox("Choose a city", sorted(fdf[city_col].unique()))
    city_df = fdf[fdf[city_col] == selected_city]
    yearly  = city_df.groupby("year")["aqi_overall"].mean()

    if len(yearly) < 2:
        avg_c = city_df["aqi_overall"].mean()
        max_c = city_df["aqi_overall"].max()
        top_c = city_df["aqi_category"].mode()[0] if not city_df["aqi_category"].mode().empty else "N/A"
        d1, d2, d3 = st.columns(3)
        d1.metric("Avg AQI Score",      f"{avg_c:.0f}")
        d2.metric("Peak AQI Recorded",  f"{max_c:.0f}")
        d3.metric("Dominant Condition", top_c)
        st.info(AQI_ADVICE.get(top_c, ""))
    else:
        delta = yearly.iloc[-1] - yearly.iloc[0]
        trend = "Improving ↓" if delta < 0 else "Worsening ↑"
        m1, m2, m3 = st.columns(3)
        m1.metric("Avg AQI Score", f"{city_df['aqi_overall'].mean():.0f}")
        m2.metric(f"Latest Year ({yearly.index[-1]})", f"{yearly.iloc[-1]:.0f}",
                  delta=f"{delta:+.0f} vs {yearly.index[0]}", delta_color="inverse")
        m3.metric("Long-term Trend", trend)

        fig, ax = make_fig(figsize=(9, 3.5))
        lc = "#EF4444" if delta > 0 else "#22C55E"
        ax.plot(yearly.index, yearly.values, color=lc, linewidth=2.5,
                marker="o", markersize=7, markerfacecolor=CHART_BG,
                markeredgewidth=2.2, markeredgecolor=lc)
        ax.fill_between(yearly.index, yearly.values, alpha=0.08, color=lc)
        ax.axhspan(0,   50,  alpha=0.06, color="#22C55E")
        ax.axhspan(50,  100, alpha=0.06, color="#F59E0B")
        ax.axhspan(100, max(300, yearly.max() + 20), alpha=0.05, color="#EF4444")
        ax.set_ylabel("Average AQI Score")
        ax.set_xlabel("Year")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        style_ax(ax, grid_axis="y")
        plt.tight_layout(pad=1.2)
        st.pyplot(fig, transparent=True)
        plt.close()

        top_c = city_df["aqi_category"].mode()[0] \
            if not city_df["aqi_category"].mode().empty else "Moderate"
        st.caption(AQI_ADVICE.get(top_c, ""))

    st.markdown("---")
    st.subheader("Season at a glance")

    season_avg = fdf.groupby("season")["aqi_overall"].mean().reindex(avail).dropna()
    best_s  = season_avg.idxmin()
    worst_s = season_avg.idxmax()

    purple_shades  = ["#7C3AED", "#6D28D9", "#5B21B6", "#4C1D95"]
    sorted_seasons = season_avg.sort_values().index.tolist()

    cols = st.columns(len(season_avg), gap="small")
    for col, (season, val) in zip(cols, season_avg.items()):
        rank   = sorted_seasons.index(season)
        border = purple_shades[rank % len(purple_shades)]
        if season == best_s:
            tag = '<span class="season-tag best">Cleanest Season</span>'
        elif season == worst_s:
            tag = '<span class="season-tag worst">Most Polluted</span>'
        else:
            tag = '<span class="season-tag neutral">Mid-range</span>'
        col.markdown(
            f"""<div class="season-card" style="border-top: 3px solid {border};">
                <div class="s-name">{season}</div>
                <div class="s-score">{val:.0f}</div>
                <div class="s-sub">Avg AQI Score</div>
                {tag}
            </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 4 — FORECAST TOMORROW'S AQI  (simplified for end users)
# ════════════════════════════════════════════════════════════════════════════════

elif page == "Forecast Tomorrow's AQI":

    st.title("Forecast Tomorrow's AQI")
    st.caption(
        "Enter yesterday's pollution readings to get a prediction for tomorrow's air quality."
    )
    st.markdown("---")

    # ── Load model artifacts ─────────────────────────────────────────────────
    @st.cache_resource
    def load_model_artifacts():
        try:
            model        = joblib.load(MODEL_PATH)
            encoder      = joblib.load(ENCODER_PATH)
            feature_cols = joblib.load(FEATURES_PATH)
            return model, encoder, feature_cols
        except FileNotFoundError:
            return None, None, None

    model, encoder, feature_cols = load_model_artifacts()

    if model is None:
        st.error(
            "Model files not found. Run `python run_pipeline.py` first to train the model.",
            icon="🚫",
        )
        st.stop()

    # ── Presets ──────────────────────────────────────────────────────────────
    st.subheader("Start with a scenario")
    st.caption("Load a typical day's readings to auto-fill the inputs, or enter your own values.")

    p1, p2, p3    = st.columns(3, gap="small")
    chosen_preset = None
    if p1.button("🌿  Clean Day",    use_container_width=True): chosen_preset = "Clean Day"
    if p2.button("🌤  Average Day",  use_container_width=True): chosen_preset = "Average Day"
    if p3.button("🏭  Polluted Day", use_container_width=True): chosen_preset = "Polluted Day"

    preset_vals = PRESETS.get(chosen_preset, PRESETS["Average Day"])
    if chosen_preset:
        st.info(f"Loaded: **{chosen_preset}** — adjust the values below if needed.")

    # ── Input section ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Yesterday's sensor readings")

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        pm25 = st.number_input(
            "PM2.5 — Fine Particles (µg/m³)",
            help="Fine particles that penetrate deep into the lungs.",
            min_value=0.0, max_value=500.0, value=float(preset_vals["pm25"]), step=1.0,
        )
        pm10 = st.number_input(
            "PM10 — Coarse Dust (µg/m³)",
            help="Larger particles — irritate nose and throat.",
            min_value=0.0, max_value=600.0, value=float(preset_vals["pm10"]), step=1.0,
        )
    with col2:
        no2 = st.number_input(
            "NO₂ — Traffic Pollution (µg/m³)",
            help="Gas from vehicle exhaust — harmful near busy roads.",
            min_value=0.0, max_value=800.0, value=float(preset_vals["no2"]), step=1.0,
        )
        so2 = st.number_input(
            "SO₂ — Industrial Smoke (µg/m³)",
            help="Gas from factories and power plants.",
            min_value=0.0, max_value=2100.0, value=float(preset_vals["so2"]), step=1.0,
        )
    with col3:
        co = st.number_input(
            "CO — Carbon Monoxide (µg/m³)",
            help="Colorless, odorless exhaust gas.",
            min_value=0.0, max_value=50000.0, value=float(preset_vals["co"]), step=10.0,
        )
        o3 = st.number_input(
            "O₃ — Ground-Level Ozone (µg/m³)",
            help="Forms when sunlight reacts with pollution.",
            min_value=0.0, max_value=1000.0, value=float(preset_vals["o3"]), step=1.0,
        )

    # ── Optional AQI inputs ───────────────────────────────────────────────────
    st.markdown("---")
    use_aqi = st.checkbox(
        "I also know yesterday's AQI score (improves accuracy)",
        value=False,
    )
    if use_aqi:
        aqi_col1, aqi_col2 = st.columns(2, gap="medium")
        aqi_yesterday    = aqi_col1.number_input(
            "AQI score yesterday",    min_value=0.0, max_value=500.0, value=100.0, step=1.0)
        aqi_two_days_ago = aqi_col2.number_input(
            "AQI score two days ago", min_value=0.0, max_value=500.0, value=95.0,  step=1.0)
    else:
        aqi_yesterday    = np.nan
        aqi_two_days_ago = np.nan

    # ── Predict ──────────────────────────────────────────────────────────────
    st.markdown("---")

    if st.button("Forecast Tomorrow's Air Quality", use_container_width=True, type="primary"):

        yesterday_readings    = {"pm25": pm25, "pm10": pm10, "no2": no2,
                                 "so2": so2,   "co": co,     "o3": o3}
        two_days_ago_readings = {p: v * 0.95 for p, v in yesterday_readings.items()}

        features_df = build_forecast_features(
            yesterday        = yesterday_readings,
            two_days_ago     = two_days_ago_readings,
            aqi_yesterday    = aqi_yesterday,
            aqi_two_days_ago = aqi_two_days_ago,
        )
        features_df = features_df.reindex(columns=feature_cols, fill_value=np.nan)

        pred_enc = model.predict(features_df)[0]
        pred_cat = encoder.inverse_transform([pred_enc])[0]
        color    = AQI_COLORS.get(pred_cat, "#8B5CF6")

        # ── Result card ──────────────────────────────────────────────────────
        st.markdown(
            f"""<div class="result-card" style="background: linear-gradient(135deg, {color}CC, {color});">
                <p class="rc-label">Tomorrow's Forecast</p>
                <p class="rc-value">{pred_cat}</p>
                <p style="color:rgba(255,255,255,0.80); margin:6px 0 0; font-size:13px;">
                    Based on yesterday's readings and recent pollution trends
                </p>
            </div>""",
            unsafe_allow_html=True,
        )

        # ── Health advice ─────────────────────────────────────────────────────
        st.info(AQI_ADVICE.get(pred_cat, "Air quality information unavailable."))

        # ── Confidence indicator (plain English, no ML jargon) ────────────────
        if hasattr(model, "predict_proba"):
            probas    = model.predict_proba(features_df)[0]
            top_proba = float(probas.max())
            conf_text, conf_icon = confidence_label(top_proba)
            st.markdown(
                f"""<div style="
                    margin-top: 16px;
                    padding: 12px 16px;
                    border-radius: 10px;
                    border: 1px solid #E2E8F0;
                    background: #F8FAFC;
                    font-size: 14px;
                    color: #475569;
                ">
                    {conf_icon} &nbsp;<strong>Forecast confidence:</strong> {conf_text}
                </div>""",
                unsafe_allow_html=True,
            )