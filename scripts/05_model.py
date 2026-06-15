# scripts/05_model.py  —  FULL REPLACEMENT

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

BASE       = Path(__file__).parent.parent
DATA_PATH  = BASE / "data/processed/india_aqi_processed.csv"
ASSETS_DIR = BASE / "assets"
MODEL_DIR  = BASE / "models"
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. LOAD & SORT ────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows")

city_col = "city" if "city" in df.columns else "city_name"
date_col = "date" if "date" in df.columns else "record_date"

df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.sort_values([city_col, date_col]).reset_index(drop=True)

# ── 2. ENGINEER LAG FEATURES (this is what makes it a real ML problem) ────────
POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each city, create:
      - lag-1 and lag-2 day pollutant readings  (what was air like yesterday?)
      - 3-day and 7-day rolling averages         (short and medium-term trend)
      - day-of-week and month                    (seasonal/weekly patterns)
    
    Target: NEXT day's aqi_category (shift -1 within each city group)
    """
    parts = []

    for city, group in df.groupby(city_col):
        g = group.copy().sort_values(date_col)

        # Lag features — yesterday's and two days ago readings
        for col in POLLUTANTS:
            g[f"{col}_lag1"] = g[col].shift(1)
            g[f"{col}_lag2"] = g[col].shift(2)

        # Rolling averages — 3-day and 7-day trend
        for col in POLLUTANTS:
            g[f"{col}_roll3"] = g[col].shift(1).rolling(3, min_periods=2).mean()
            g[f"{col}_roll7"] = g[col].shift(1).rolling(7, min_periods=3).mean()

        # AQI trend — was air quality getting better or worse?
        if "aqi_overall" in g.columns:
            g["aqi_lag1"]     = g["aqi_overall"].shift(1)
            g["aqi_lag2"]     = g["aqi_overall"].shift(2)
            g["aqi_roll3"]    = g["aqi_overall"].shift(1).rolling(3, min_periods=2).mean()
            g["aqi_delta"]    = g["aqi_overall"].shift(1) - g["aqi_overall"].shift(2)  # trend direction

        # Calendar features
        g["day_of_week"] = g[date_col].dt.dayofweek
        g["month"]       = g[date_col].dt.month

        # ── TARGET: tomorrow's category (shift label back by 1) ──────────────
        g["target_category"] = g["aqi_category"].shift(-1)

        parts.append(g)

    return pd.concat(parts, ignore_index=True)


df_feat = engineer_features(df)

# Drop rows where we have no target (last day of each city) or no lag features
df_feat = df_feat.dropna(subset=["target_category"])
df_feat = df_feat.dropna(subset=[f"{p}_lag1" for p in POLLUTANTS], how="all")

print(f"After feature engineering: {len(df_feat)} rows")
print(f"Target distribution:\n{df_feat['target_category'].value_counts()}\n")

# ── 3. DEFINE FEATURE COLUMNS ────────────────────────────────────────────────
# Notice: we do NOT include today's raw pm25/pm10 etc. as direct features.
# We only use lagged/rolled versions — information available at prediction time.
LAG_FEATURES  = [f"{p}_lag1"  for p in POLLUTANTS] + \
                [f"{p}_lag2"  for p in POLLUTANTS]
ROLL_FEATURES = [f"{p}_roll3" for p in POLLUTANTS] + \
                [f"{p}_roll7" for p in POLLUTANTS]
AQI_FEATURES  = ["aqi_lag1", "aqi_lag2", "aqi_roll3", "aqi_delta"] \
                if "aqi_lag1" in df_feat.columns else []
CAL_FEATURES  = ["day_of_week", "month"]

FEATURE_COLS = LAG_FEATURES + ROLL_FEATURES + AQI_FEATURES + CAL_FEATURES
FEATURE_COLS = [c for c in FEATURE_COLS if c in df_feat.columns]
TARGET_COL   = "target_category"

print(f"Features used ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# ── 4. FILTER RARE CLASSES & ENCODE ──────────────────────────────────────────
class_counts  = df_feat[TARGET_COL].value_counts()
valid_classes = class_counts[class_counts >= 5].index
df_feat = df_feat[df_feat[TARGET_COL].isin(valid_classes)]

X = df_feat[FEATURE_COLS]
y = df_feat[TARGET_COL]

label_enc = LabelEncoder()
y_enc = label_enc.fit_transform(y)
print(f"Classes: {list(label_enc.classes_)}")

# ── 5. TEMPORAL TRAIN/TEST SPLIT (not random!) ───────────────────────────────
# IMPORTANT: For time-series data you must split by time, not randomly.
# Random split leaks future information into training.
df_feat_sorted = df_feat.sort_values(date_col)
split_idx = int(len(df_feat_sorted) * 0.8)

train_df = df_feat_sorted.iloc[:split_idx]
test_df  = df_feat_sorted.iloc[split_idx:]

X_train = train_df[FEATURE_COLS]
X_test  = test_df[FEATURE_COLS]
y_train = label_enc.transform(train_df[TARGET_COL])
y_test  = label_enc.transform(test_df[TARGET_COL])

print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
print(f"Train date range: {train_df[date_col].min().date()} → {train_df[date_col].max().date()}")
print(f"Test  date range: {test_df[date_col].min().date()} → {test_df[date_col].max().date()}")

# ── 6. BASELINE MODEL (always include this) ──────────────────────────────────
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
dummy_f1 = f1_score(y_test, dummy.predict(X_test), average="weighted")
print(f"\nBaseline (most frequent) F1: {dummy_f1:.4f}")
print("Your model must beat this to be meaningful.\n")

# ── 7. MODELS ─────────────────────────────────────────────────────────────────
models = {
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,          # constrained to reduce overfit
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,    # lower = more conservative
            subsample=0.8,
            random_state=42
        ))
    ]),
}

# Time-series CV: always train on past, validate on future
# Using simple 5-fold stratified as approximation (TimeSeriesSplit ideal but needs sufficient data)
min_class = int(df_feat[TARGET_COL].value_counts().min())
n_splits  = min(5, max(2, min_class))
cv = StratifiedKFold(n_splits=n_splits, shuffle=False)  # shuffle=False for temporal respect

results = {}
print("─── Cross-Validation ──────────────────────────────────────────")
for name, pipeline in models.items():
    cv_scores = cross_val_score(pipeline, X_train, y_train,
                                cv=cv, scoring="f1_weighted", n_jobs=-1)
    results[name] = {"cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(), "pipeline": pipeline}
    print(f"  {name:<22} CV F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 8. BEST MODEL ─────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["cv_mean"])
best_pipe = results[best_name]["pipeline"]
print(f"\nBest model: {best_name}")
best_pipe.fit(X_train, y_train)

y_pred = best_pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average="weighted")

print(f"\n─── Test Results ({best_name}) ────────────────────────────────")
print(f"  Baseline F1   : {dummy_f1:.4f}")
print(f"  Model F1      : {f1:.4f}  (+{f1 - dummy_f1:.4f} over baseline)")
print(f"  Accuracy      : {acc:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_enc.classes_))

# ── 9. CHARTS ─────────────────────────────────────────────────────────────────

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_enc.classes_,
            yticklabels=label_enc.classes_, ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}\n(predicting NEXT DAY's AQI category)",
             fontsize=12, fontweight="bold")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "chart7_confusion_matrix.png")
plt.close()
print("Saved chart7_confusion_matrix.png")

# Feature importance
clf = best_pipe.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    feat_df = (pd.DataFrame({"feature": FEATURE_COLS,
                              "importance": clf.feature_importances_})
               .sort_values("importance", ascending=True)
               .tail(15))  # top 15 only

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = sns.color_palette("YlOrRd", len(feat_df))
    ax.barh(feat_df["feature"], feat_df["importance"], color=colors)
    ax.set_title(f"Top 15 Feature Importances — {best_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance (Gini)")
    for i, (val, _) in enumerate(zip(feat_df["importance"], feat_df["feature"])):
        ax.text(val + 0.001, i, f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "chart8_feature_importance.png")
    plt.close()
    print("Saved chart8_feature_importance.png")

# Model vs baseline comparison
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(["Baseline\n(Most Frequent)", f"{best_name}\n(Lag Features)"],
              [dummy_f1, f1],
              color=["#94A3B8", "#7C3AED"], alpha=0.85)
for bar, val in zip(bars, [dummy_f1, f1]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.4f}", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.1)
ax.set_ylabel("Weighted F1 Score")
ax.set_title("Model vs Baseline — Next-Day AQI Forecasting", fontsize=13, fontweight="bold")
ax.axhline(dummy_f1, color="#94A3B8", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(ASSETS_DIR / "chart9_model_vs_baseline.png")
plt.close()
print("Saved chart9_model_vs_baseline.png")

# ── 10. SAVE ──────────────────────────────────────────────────────────────────
joblib.dump(best_pipe, MODEL_DIR / "aqi_model.pkl")
joblib.dump(label_enc, MODEL_DIR / "label_encoder.pkl")
joblib.dump(FEATURE_COLS, MODEL_DIR / "feature_cols.pkl")  # save feature list too
print(f"\nModel saved: {MODEL_DIR / 'aqi_model.pkl'}")

# ── 11. SAMPLE PREDICTIONS ────────────────────────────────────────────────────
print("\n─── Sample Predictions (Next-Day Forecast) ───────────────────")
sample = pd.DataFrame([{
    "pm25_lag1": 80,  "pm25_lag2": 75,  "pm25_roll3": 78,  "pm25_roll7": 72,
    "pm10_lag1": 120, "pm10_lag2": 115, "pm10_roll3": 118, "pm10_roll7": 110,
    "no2_lag1":  50,  "no2_lag2":  45,  "no2_roll3":  48,  "no2_roll7":  44,
    "so2_lag1":  20,  "so2_lag2":  18,  "so2_roll3":  19,  "so2_roll7":  17,
    "co_lag1":  500,  "co_lag2": 480,   "co_roll3": 490,   "co_roll7": 470,
    "o3_lag1":   40,  "o3_lag2":  38,   "o3_roll3":  39,   "o3_roll7":  37,
    "aqi_lag1": 145,  "aqi_lag2": 138,  "aqi_roll3": 142,  "aqi_delta": 7,
    "day_of_week": 0, "month": 12,
}])

# Only keep columns the model was trained on
sample = sample.reindex(columns=FEATURE_COLS, fill_value=np.nan)
pred_cat = label_enc.inverse_transform(best_pipe.predict(sample))[0]
print(f"  Yesterday PM2.5=80, AQI=145 → Predicted tomorrow: {pred_cat}")
print("\nDone!")