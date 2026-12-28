"""External Kaggle dataset inspector and 50-spot snapshot allocation adapter.

Loads `data/IIoT_Smart_Parking_Management.csv` (1,000 rows, 28 columns, 50 spots).
Honesty note:
- Timestamps in this Kaggle file are spaced ~30.65 hours apart (2021-01-01 to 2024-06-30)
  with independent synthetic Occupancy_Rate values, so 30-minute time-series forecasting
  cannot be evaluated on it.
- Instead, this module inspects the dataset's schema/sensor stats and maps the 50 unique
  spots (Zone A-D, Proximity_To_Exit, Electric_Vehicle, Occupancy_Status) into the
  paper's Multi-Criteria Allocation engine as an independent external testbed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.allocation import AlgorithmType, BaySpec, VehicleType, allocate_bay

KAGGLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "IIoT_Smart_Parking_Management.csv"


def load_kaggle_df(csv_path: Path = KAGGLE_CSV_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Kaggle CSV not found at {csv_path}")
    return pd.read_csv(csv_path)


def build_kaggle_50_spots(df: pd.DataFrame) -> List[BaySpec]:
    """Build a 50-bay snapshot from the latest record of each Parking_Spot_ID (1..50)."""
    latest = (
        df.sort_values("Timestamp")
        .groupby("Parking_Spot_ID", as_index=False)
        .last()
        .sort_values("Parking_Spot_ID")
    )
    spots: List[BaySpec] = []
    for _, row in latest.iterrows():
        spot_id = int(row["Parking_Spot_ID"])
        section = str(row["Parking_Lot_Section"]).strip()
        dist = round(float(row["Proximity_To_Exit"]), 1)
        is_ev = bool(int(row["Electric_Vehicle"]) == 1 or str(row["Vehicle_Type"]).strip().lower() == "electric vehicle")
        raw_status = str(row["Occupancy_Status"]).strip().lower()
        status = "occupied" if raw_status == "occupied" else "vacant"
        spots.append(
            BaySpec(
                id=spot_id,
                code=f"K-{spot_id:02d}",
                section=section,
                distance_to_exit=dist,
                ev_flag=is_ev,
                accessible_flag=False,  # Kaggle schema has no accessible bay column
                status=status,
            )
        )
    return spots


def summarize_kaggle_dataset(csv_path: Path = KAGGLE_CSV_PATH) -> Dict[str, Any]:
    """Return honest diagnostics, zone breakdown, and sensor means for the Kaggle CSV."""
    df = load_kaggle_df(csv_path)
    ts = pd.to_datetime(df["Timestamp"])
    mean_step_hours = round(float(ts.diff().dt.total_seconds().mean() / 3600.0), 2)
    lag1_corr = round(float(df["Occupancy_Rate"].autocorr(lag=1)), 3)

    sensor_cols = [
        "Sensor_Reading_Proximity",
        "Sensor_Reading_Pressure",
        "Sensor_Reading_Ultrasonic",
        "Weather_Temperature",
        "Proximity_To_Exit",
    ]
    grouped = df.groupby("Occupancy_Status")[sensor_cols].mean().round(2).to_dict(orient="index")

    spots = build_kaggle_50_spots(df)
    zone_counts: Dict[str, Dict[str, int]] = {}
    for s in spots:
        z = zone_counts.setdefault(s.section, {"total": 0, "vacant": 0, "occupied": 0, "ev": 0})
        z["total"] += 1
        z["vacant"] += int(s.status == "vacant")
        z["occupied"] += int(s.status == "occupied")
        z["ev"] += int(s.ev_flag)

    return {
        "file_name": csv_path.name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "unique_spots": int(df["Parking_Spot_ID"].nunique()),
        "date_start": str(ts.min().date()),
        "date_end": str(ts.max().date()),
        "mean_step_hours": mean_step_hours,
        "occupancy_rate_lag1_corr": lag1_corr,
        "overall_status_counts": df["Occupancy_Status"].value_counts().to_dict(),
        "zone_snapshot": zone_counts,
        "sensor_means_by_status": grouped,
        "forecasting_suitability_note": (
            f"Not suitable for 30-min time-series forecasting: timestamps are {mean_step_hours} h apart "
            f"and Occupancy_Rate lag-1 autocorrelation is {lag1_corr} (near zero). "
            "Used here purely as an external 50-spot snapshot testbed for Multi-Criteria Bay Allocation."
        ),
    }


def allocate_on_kaggle_snapshot(
    spots: List[BaySpec],
    vehicle_type: VehicleType = "normal",
    algorithm: AlgorithmType = "multi_criteria",
) -> Dict[str, Any]:
    """Run paper's allocation formula on the in-memory 50-spot Kaggle snapshot."""
    # Kaggle CSV has no accessible flag; treat accessible requests gracefully if none exist
    decision = allocate_bay(spots, vehicle_type=vehicle_type, algorithm=algorithm)
    if decision.bay is None:
        return {"ok": False, "detail": f"No suitable vacant Kaggle spot for '{vehicle_type}'."}

    decision.bay.status = "reserved"
    return {
        "ok": True,
        "bay_id": decision.bay.id,
        "bay_code": decision.bay.code,
        "section": decision.bay.section,
        "distance_to_exit": decision.bay.distance_to_exit,
        "ev_flag": decision.bay.ev_flag,
        "vehicle_type": vehicle_type,
        "algorithm": algorithm,
        "score": decision.score,
        "breakdown": decision.breakdown,
    }
