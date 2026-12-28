"""Random Forest 30-minute occupancy forecaster & baseline comparisons (Layer 3).

Implements Section III-D & Section IV-B of the paper:
- Cyclical sine/cosine encoding for hour (period 24) and day of week (period 7).
- Lagged occupancy inputs (30 min and 60 min earlier) + ordinal weather state.
- Chronological 80/20 train/test split (3,454 train / 864 test records).
- scikit-learn RandomForestRegressor(n_estimators=100, max_depth=14).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_generator import WEATHER_TO_CODE, generate_occupancy_dataset

FEATURE_COLUMNS_ALL = [
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
    "occ_lag_30m",
    "occ_lag_60m",
    "weather_code",
]

FEATURE_COLUMNS_NO_LAG = [
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
    "weather_code",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical trigonometric hour/day encodings per Eq. (1)."""
    out = df.copy()
    out["sin_hour"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["sin_dow"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["cos_dow"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    if "weather_code" not in out.columns and "weather" in out.columns:
        out["weather_code"] = out["weather"].map(WEATHER_TO_CODE).fillna(0).astype(int)
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return MAE (percentage points), RMSE (percentage points), and R^2 per Eqs. (4)-(6)."""
    y_true_pct = y_true * 100.0
    y_pred_pct = y_pred * 100.0
    return {
        "mae": round(float(mean_absolute_error(y_true_pct, y_pred_pct)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true_pct, y_pred_pct))), 2),
        "r2": round(float(r2_score(y_true_pct, y_pred_pct)), 3),
    }


@dataclass
class ForecastArtifacts:
    model: RandomForestRegressor
    metrics_table: List[Dict[str, object]]
    feature_importances: Dict[str, float]
    test_timestamps: List[str]
    test_actual_pct: List[float]
    test_pred_pct: List[float]
    train_count: int
    test_count: int


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    model_path: Path | None = None,
    seed: int = 42,
) -> ForecastArtifacts:
    """Train Random Forest & all 5 baselines on chronological 80/20 split."""
    if df is None:
        df = generate_occupancy_dataset(days=90, seed=seed)

    feat_df = engineer_features(df)
    split_idx = int(len(feat_df) * 0.80)  # 3,454 train / 864 test for 4,318 rows
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    y_train = train_df["target_occupancy"].to_numpy()
    y_test = test_df["target_occupancy"].to_numpy()

    results: List[Dict[str, object]] = []

    # 1. Persistence (last known value = occ_lag_30m)
    pred_persist = test_df["occ_lag_30m"].to_numpy()
    results.append({"method": "Persistence (last value)", **compute_metrics(y_test, pred_persist)})

    # 2. Moving average (2 lags)
    pred_ma2 = 0.5 * (test_df["occ_lag_30m"].to_numpy() + test_df["occ_lag_60m"].to_numpy())
    results.append({"method": "Moving average (2 lags)", **compute_metrics(y_test, pred_ma2)})

    # 3. Historical hourly average (mean occupancy per half-hour slot in training data)
    hourly_means = train_df.groupby("hour")["target_occupancy"].mean().to_dict()
    global_mean = float(np.mean(y_train))
    pred_hourly = np.array([hourly_means.get(h, global_mean) for h in test_df["hour"]], dtype=float)
    results.append({"method": "Historical hourly average", **compute_metrics(y_test, pred_hourly)})

    # 4. Linear regression (all inputs)
    lr = LinearRegression()
    lr.fit(train_df[FEATURE_COLUMNS_ALL], y_train)
    pred_lr = np.clip(lr.predict(test_df[FEATURE_COLUMNS_ALL]), 0.0, 1.0)
    results.append({"method": "Linear regression", **compute_metrics(y_test, pred_lr)})

    # 5. Random Forest, no lag inputs
    rf_nolag = RandomForestRegressor(n_estimators=100, max_depth=14, random_state=seed, n_jobs=1)
    rf_nolag.fit(train_df[FEATURE_COLUMNS_NO_LAG], y_train)
    pred_rf_nolag = np.clip(rf_nolag.predict(test_df[FEATURE_COLUMNS_NO_LAG]), 0.0, 1.0)
    results.append({"method": "Random Forest, no lag inputs", **compute_metrics(y_test, pred_rf_nolag)})

    # 6. Random Forest, all inputs (proposed model)
    rf_all = RandomForestRegressor(n_estimators=100, max_depth=14, random_state=seed, n_jobs=1)
    rf_all.fit(train_df[FEATURE_COLUMNS_ALL], y_train)
    pred_rf_all = np.clip(rf_all.predict(test_df[FEATURE_COLUMNS_ALL]), 0.0, 1.0)
    results.append({"method": "Random Forest, all inputs", **compute_metrics(y_test, pred_rf_all)})

    importances = {
        col: round(float(imp) * 100.0, 2)
        for col, imp in zip(FEATURE_COLUMNS_ALL, rf_all.feature_importances_)
    }

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(rf_all, f)

    return ForecastArtifacts(
        model=rf_all,
        metrics_table=results,
        feature_importances=importances,
        test_timestamps=[str(ts) for ts in test_df["target_timestamp"].iloc[-96:].values],
        test_actual_pct=[round(float(v) * 100.0, 2) for v in y_test[-96:]],
        test_pred_pct=[round(float(v) * 100.0, 2) for v in pred_rf_all[-96:]],
        train_count=len(train_df),
        test_count=len(test_df),
    )


def predict_single_step(
    model: RandomForestRegressor,
    hour: float,
    day_of_week: int,
    occ_lag_30m: float,
    occ_lag_60m: float,
    weather: str = "clear",
) -> float:
    """Predict lot occupancy ratio (0..1) 30 minutes ahead for one feature vector."""
    w_code = WEATHER_TO_CODE.get(weather.lower(), 0)
    x = pd.DataFrame(
        [
            {
                "sin_hour": np.sin(2.0 * np.pi * hour / 24.0),
                "cos_hour": np.cos(2.0 * np.pi * hour / 24.0),
                "sin_dow": np.sin(2.0 * np.pi * day_of_week / 7.0),
                "cos_dow": np.cos(2.0 * np.pi * day_of_week / 7.0),
                "occ_lag_30m": float(np.clip(occ_lag_30m, 0.0, 1.0)),
                "occ_lag_60m": float(np.clip(occ_lag_60m, 0.0, 1.0)),
                "weather_code": w_code,
            }
        ]
    )
    return float(np.clip(model.predict(x)[0], 0.0, 1.0))


def predict_24h_curve(
    model: RandomForestRegressor,
    start_hour: float,
    day_of_week: int,
    current_occ: float,
    prev_occ: float,
    weather: str = "clear",
) -> List[Dict[str, object]]:
    """Roll out an autoregressive 24-hour (48 half-hour steps) occupancy forecast."""
    curve: List[Dict[str, object]] = []
    lag_30 = current_occ
    lag_60 = prev_occ

    for step in range(1, 49):
        h = (start_hour + 0.5 * step) % 24.0
        dow = (day_of_week + int((start_hour + 0.5 * step) // 24.0)) % 7
        pred = predict_single_step(model, h, dow, lag_30, lag_60, weather=weather)
        hh = int(h)
        mm = 30 if (h - hh) >= 0.49 else 0
        curve.append({"label": f"{hh:02d}:{mm:02d}", "predicted_pct": round(pred * 100.0, 1)})
        lag_60 = lag_30
        lag_30 = pred

    return curve
