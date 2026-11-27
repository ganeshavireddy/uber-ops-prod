import glob
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
DEFAULT_FEATURES_PATH = os.path.join(BASE_DIR, "feature_names.pkl")

FEATURE_COLUMNS = [
    "PULocationID",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "traffic_congestion",
    "weather_main_Rain",
    "active_events",
]

KNOWN_ZONES = [
    1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 40, 41, 42, 43,
    48, 50, 61, 68, 79, 87, 88, 132, 138, 161, 162, 163, 164,
    230, 231, 236, 237, 249, 261,
]


def _generate_synthetic_training_data(seed: int = 42) -> pd.DataFrame:
    """Generate realistic NYC hourly ride demand when raw TLC parquet files are unavailable."""
    rng = np.random.default_rng(seed)
    high_volume_zones = {132, 138, 161, 162, 163, 164, 230, 231, 236, 237, 79, 249}
    rows = []

    for zone_id in KNOWN_ZONES:
        zone_mult = 1.65 if zone_id in high_volume_zones else 0.85
        for day_of_week in range(7):
            is_weekend = 1 if day_of_week >= 5 else 0
            for hour in range(24):
                # Dual rush-hour curve on weekdays; shifted nightlife peak on weekends
                if is_weekend:
                    base = 55 + 95 * np.exp(-((hour - 20) ** 2) / 18.0) + 45 * np.exp(-((hour - 13) ** 2) / 12.0)
                else:
                    morning = 105 * np.exp(-((hour - 8.5) ** 2) / 5.5)
                    evening = 135 * np.exp(-((hour - 18.0) ** 2) / 7.0)
                    base = 35 + morning + evening

                for rain in (0, 1):
                    traffic = float(np.clip(0.2 + 0.65 * (base / 180.0) + rng.normal(0, 0.05), 0.05, 1.0))
                    events = int(rng.choice([0, 2, 5, 10], p=[0.5, 0.25, 0.15, 0.10]))
                    demand = base * zone_mult * (1.25 if rain else 1.0) + events * 3.5 + traffic * 18.0
                    demand = max(5, int(round(demand + rng.normal(0, 4))))
                    rows.append(
                        {
                            "PULocationID": zone_id,
                            "hour": hour,
                            "day_of_week": day_of_week,
                            "is_weekend": is_weekend,
                            "traffic_congestion": traffic,
                            "weather_main_Rain": rain,
                            "active_events": events,
                            "trip_count": demand,
                        }
                    )

    df = pd.DataFrame(rows)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    return df


def _load_parquet_training_data() -> pd.DataFrame:
    """Load and aggregate real NYC TLC parquet files if present in data/raw."""
    parquet_files = glob.glob(os.path.join(DATA_DIR, "*.parquet"))
    if not parquet_files:
        return pd.DataFrame()

    df_list = []
    for f in parquet_files:
        try:
            temp = pd.read_parquet(f, columns=["tpep_pickup_datetime", "PULocationID"])
            df_list.append(temp)
        except Exception as e:
            print(f"⚠️ Error reading {f}: {e}")

    if not df_list:
        return pd.DataFrame()

    df = pd.concat(df_list, ignore_index=True)
    df["pickup_dt"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["date_only"] = df["pickup_dt"].dt.normalize()
    df["hour"] = df["pickup_dt"].dt.hour
    df["day_of_week"] = df["pickup_dt"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Average hourly rides per zone/day-of-week rather than cumulative sum across the month
    daily_hourly = (
        df.groupby(["date_only", "PULocationID", "hour", "day_of_week", "is_weekend"])
        .size()
        .reset_index(name="trip_count")
    )
    agg_df = (
        daily_hourly.groupby(["PULocationID", "hour", "day_of_week", "is_weekend"])["trip_count"]
        .mean()
        .reset_index()
    )
    agg_df["hour_sin"] = np.sin(2 * np.pi * agg_df["hour"] / 24.0)
    agg_df["hour_cos"] = np.cos(2 * np.pi * agg_df["hour"] / 24.0)
    agg_df["traffic_congestion"] = 0.5
    agg_df["weather_main_Rain"] = 0
    agg_df["active_events"] = 0
    return agg_df


def train_model(model_path: str = DEFAULT_MODEL_PATH, features_path: str = DEFAULT_FEATURES_PATH):
    """Train demand prediction RandomForestRegressor and save artifacts."""
    agg_df = _load_parquet_training_data()
    if agg_df.empty:
        print("ℹ️ No .parquet files found in data/raw. Training baseline model on synthetic NYC demand curves...")
        agg_df = _generate_synthetic_training_data()
    else:
        print(f"📊 Loaded {len(agg_df)} aggregated NYC TLC hourly slots.")

    X = agg_df[FEATURE_COLUMNS]
    y = agg_df["trip_count"]

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X, y)

    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(FEATURE_COLUMNS, features_path)
    print(f"✅ Model trained on {len(agg_df)} slots and saved to {model_path}.")
    return model


if __name__ == "__main__":
    train_model()
