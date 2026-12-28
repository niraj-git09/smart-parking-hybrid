"""FastAPI backend, WebSocket live broadcast hub, and unified 4-layer API (Layers 2, 3, 4)."""

from __future__ import annotations

import base64
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.allocation import (
    AlgorithmType,
    BaySpec,
    VehicleType,
    allocate_bay,
    run_allocation_simulation,
)
from src.data_generator import (
    generate_occupancy_dataset,
    render_simulated_frame,
)
from src.database import BASE_DIR, DATA_DIR, Bay, Event, bay_rows_to_specs, get_db, init_db
from src.forecasting import (
    ForecastArtifacts,
    predict_24h_curve,
    predict_single_step,
    train_and_evaluate,
)
from src.kaggle_analysis import (
    KAGGLE_CSV_PATH,
    allocate_on_kaggle_snapshot,
    build_kaggle_50_spots,
    load_kaggle_df,
    summarize_kaggle_dataset,
)
from src.vision import OpenCVBayDetector, run_vision_benchmark

STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "models" / "rf_forecaster.pkl"
CSV_PATH = DATA_DIR / "synthetic_occupancy_90d.csv"


class ConnectionManager:
    """Manages active RFC 6455 WebSocket connections for instant push updates."""

    def __init__(self) -> None:
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        payload["server_ts_ms"] = round(time.time() * 1000.0, 3)
        dead: List[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


class StatusUpdateRequest(BaseModel):
    status: Literal["vacant", "occupied", "reserved"]
    source: str = "manual"


class AllocateRequest(BaseModel):
    vehicle_type: VehicleType = "normal"
    algorithm: AlgorithmType = "multi_criteria"


class VisionSimulateRequest(BaseModel):
    condition: Literal["normal", "light_change", "light_and_shadow"] = "light_and_shadow"
    method: Literal["combined", "bg_sub", "canny"] = "combined"
    sync_to_lot: bool = False
    seed: Optional[int] = None


class ResetRequest(BaseModel):
    mode: Literal["empty", "sample_busy"] = "empty"


class AppState:
    forecast_artifacts: Optional[ForecastArtifacts] = None
    vision_detector: Optional[OpenCVBayDetector] = None
    allocation_table: Optional[List[Dict[str, Any]]] = None
    vision_table: Optional[Dict[str, Dict[str, float]]] = None
    kaggle_summary: Optional[Dict[str, Any]] = None
    kaggle_spots: Optional[List[BaySpec]] = None


state = AppState()
ws_manager = ConnectionManager()


def ensure_ml_ready() -> ForecastArtifacts:
    if state.forecast_artifacts is None:
        if CSV_PATH.exists():
            import pandas as pd

            df = pd.read_csv(CSV_PATH)
        else:
            df = generate_occupancy_dataset(days=90, seed=42, save_path=CSV_PATH)
        state.forecast_artifacts = train_and_evaluate(df=df, model_path=MODEL_PATH, seed=42)
    return state.forecast_artifacts


def ensure_vision_ready() -> OpenCVBayDetector:
    if state.vision_detector is None:
        state.vision_detector = OpenCVBayDetector()
    return state.vision_detector


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    ensure_ml_ready()
    ensure_vision_ready()
    yield


app = FastAPI(
    title="Hybrid Cloud & ML Smart Parking Framework",
    description="OpenCV bay detection + Random Forest forecasting + Multi-criteria allocation + WebSocket dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serialize_lot(db: Session) -> Dict[str, Any]:
    bays = db.query(Bay).order_by(Bay.id.asc()).all()
    total = len(bays)
    vacant = sum(1 for b in bays if b.status == "vacant")
    occupied = sum(1 for b in bays if b.status == "occupied")
    reserved = sum(1 for b in bays if b.status == "reserved")

    sections: Dict[str, Dict[str, int]] = {}
    for sec in ("A", "B", "C"):
        sec_bays = [b for b in bays if b.section == sec]
        sections[sec] = {
            "total": len(sec_bays),
            "vacant": sum(1 for b in sec_bays if b.status == "vacant"),
            "occupied": sum(1 for b in sec_bays if b.status == "occupied"),
            "reserved": sum(1 for b in sec_bays if b.status == "reserved"),
        }

    return {
        "summary": {
            "total": total,
            "vacant": vacant,
            "occupied": occupied,
            "reserved": reserved,
            "occupancy_pct": round(100.0 * (occupied + reserved) / max(1, total), 1),
        },
        "sections": sections,
        "bays": [
            {
                "id": b.id,
                "code": b.code,
                "section": b.section,
                "distance_to_exit": b.distance_to_exit,
                "ev_flag": b.ev_flag,
                "accessible_flag": b.accessible_flag,
                "status": b.status,
            }
            for b in bays
        ],
    }


@app.get("/")
def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Dashboard static/index.html not found"}
    return FileResponse(index_path)


@app.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    artifacts = ensure_ml_ready()
    return {
        "status": "ok",
        "bays_in_db": db.query(Bay).count(),
        "events_in_db": db.query(Event).count(),
        "rf_estimators": artifacts.model.n_estimators,
        "ws_clients": len(ws_manager.active),
    }


@app.get("/api/bays")
def list_bays(db: Session = Depends(get_db)):
    return _serialize_lot(db)


@app.post("/api/bays/{bay_id}/status")
async def update_bay_status(
    bay_id: int,
    req: StatusUpdateRequest,
    db: Session = Depends(get_db),
):
    t0 = time.perf_counter()
    bay = db.query(Bay).filter(Bay.id == bay_id).first()
    if bay is None:
        raise HTTPException(status_code=404, detail=f"Bay {bay_id} not found")

    prev = bay.status
    bay.status = req.status
    event = Event(
        bay_id=bay.id,
        bay_code=bay.code,
        previous_status=prev,
        new_status=req.status,
        source=req.source,
        timestamp=datetime.now(timezone.utc),
    )
    db.add(event)
    db.commit()

    lot_state = _serialize_lot(db)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    await ws_manager.broadcast(
        {
            "type": "bay_update",
            "bay_id": bay.id,
            "bay_code": bay.code,
            "previous_status": prev,
            "new_status": req.status,
            "source": req.source,
            "request_ms": elapsed_ms,
            "lot": lot_state,
        }
    )
    return {"ok": True, "bay_id": bay.id, "request_ms": elapsed_ms, "lot": lot_state}


@app.post("/api/allocate")
async def allocate_bay_endpoint(req: AllocateRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    rows = db.query(Bay).order_by(Bay.id.asc()).all()
    specs = bay_rows_to_specs(rows)
    decision = allocate_bay(specs, vehicle_type=req.vehicle_type, algorithm=req.algorithm)

    if decision.bay is None:
        raise HTTPException(
            status_code=409,
            detail=f"No suitable vacant bay available for vehicle type '{req.vehicle_type}'.",
        )

    bay = next(r for r in rows if r.id == decision.bay.id)
    prev = bay.status
    bay.status = "reserved"
    db.add(
        Event(
            bay_id=bay.id,
            bay_code=bay.code,
            previous_status=prev,
            new_status="reserved",
            source=f"alloc:{req.algorithm}:{req.vehicle_type}",
            timestamp=datetime.now(timezone.utc),
        )
    )
    db.commit()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    lot_state = _serialize_lot(db)
    allocation_info = {
        "bay_id": bay.id,
        "bay_code": bay.code,
        "section": bay.section,
        "distance_to_exit": bay.distance_to_exit,
        "ev_flag": bay.ev_flag,
        "accessible_flag": bay.accessible_flag,
        "vehicle_type": req.vehicle_type,
        "algorithm": req.algorithm,
        "score": decision.score,
        "breakdown": decision.breakdown,
        "request_ms": elapsed_ms,
    }

    await ws_manager.broadcast(
        {
            "type": "allocation",
            "allocation": allocation_info,
            "lot": lot_state,
        }
    )
    return {"ok": True, "allocation": allocation_info, "lot": lot_state}


@app.post("/api/reset")
async def reset_lot(req: ResetRequest, db: Session = Depends(get_db)):
    bays = db.query(Bay).order_by(Bay.id.asc()).all()
    rng = np.random.default_rng(int(time.time()) % 10000)

    for b in bays:
        prev = b.status
        if req.mode == "sample_busy":
            new_st = "occupied" if rng.random() < 0.42 else "vacant"
        else:
            new_st = "vacant"
        if prev != new_st:
            b.status = new_st
            db.add(
                Event(
                    bay_id=b.id,
                    bay_code=b.code,
                    previous_status=prev,
                    new_status=new_st,
                    source=f"reset:{req.mode}",
                    timestamp=datetime.now(timezone.utc),
                )
            )
    db.commit()
    lot_state = _serialize_lot(db)
    await ws_manager.broadcast({"type": "lot_reset", "mode": req.mode, "lot": lot_state})
    return {"ok": True, "lot": lot_state}


@app.get("/api/events")
def list_events(limit: int = 35, db: Session = Depends(get_db)):
    rows = db.query(Event).order_by(Event.id.desc()).limit(min(limit, 200)).all()
    return {
        "events": [
            {
                "id": e.id,
                "bay_id": e.bay_id,
                "bay_code": e.bay_code,
                "previous_status": e.previous_status,
                "new_status": e.new_status,
                "source": e.source,
                "timestamp": e.timestamp.isoformat(),
            }
            for e in rows
        ]
    }


@app.get("/api/forecast")
def get_forecast(
    hour: Optional[float] = None,
    day_of_week: Optional[int] = None,
    weather: Literal["clear", "overcast", "rain"] = "clear",
    db: Session = Depends(get_db),
):
    t0 = time.perf_counter()
    artifacts = ensure_ml_ready()
    bays = db.query(Bay).all()
    live_occ_ratio = sum(1 for b in bays if b.status != "vacant") / max(1, len(bays))

    now = datetime.now()
    h = float(hour) if hour is not None else (now.hour + (0.5 if now.minute >= 30 else 0.0))
    dow = int(day_of_week) if day_of_week is not None else now.weekday()

    # Use live occupancy as the 30m lag input (relative to t+30m) and slightly smoothed lag_60m
    pred_30m = predict_single_step(
        artifacts.model,
        hour=h,
        day_of_week=dow,
        occ_lag_30m=live_occ_ratio,
        occ_lag_60m=max(0.0, live_occ_ratio * 0.95),
        weather=weather,
    )
    curve_24h = predict_24h_curve(
        artifacts.model,
        start_hour=h,
        day_of_week=dow,
        current_occ=live_occ_ratio,
        prev_occ=max(0.0, live_occ_ratio * 0.95),
        weather=weather,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "live_occupancy_pct": round(live_occ_ratio * 100.0, 1),
        "predicted_30m_pct": round(pred_30m * 100.0, 1),
        "weather": weather,
        "hour": h,
        "day_of_week": dow,
        "inference_ms": inference_ms,
        "train_records": artifacts.train_count,
        "test_records": artifacts.test_count,
        "metrics_table": artifacts.metrics_table,
        "feature_importances": artifacts.feature_importances,
        "test_last_48h": {
            "actual_pct": artifacts.test_actual_pct,
            "predicted_pct": artifacts.test_pred_pct,
        },
        "curve_24h": curve_24h,
    }


@app.post("/api/vision/simulate")
async def simulate_vision(req: VisionSimulateRequest, db: Session = Depends(get_db)):
    detector = ensure_vision_ready()
    seed = req.seed if req.seed is not None else int(time.time() * 1000) % 100000
    rng = np.random.default_rng(seed)

    occ_prob = float(rng.uniform(0.35, 0.75))
    gt_mask = rng.random(len(detector.geometry.bay_rois)) < occ_prob
    frame = render_simulated_frame(detector.geometry, gt_mask, rng, condition=req.condition)

    t0 = time.perf_counter()
    detections = detector.detect_frame(frame, method=req.method)
    vision_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    annotated = detector.annotate_frame(frame, detections)
    ok, buf = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image")
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    pred_mask = np.array([d.occupied for d in detections], dtype=bool)
    accuracy = round(100.0 * float(np.sum(pred_mask == gt_mask)) / len(gt_mask), 1)

    if req.sync_to_lot:
        bays = db.query(Bay).filter(Bay.id <= 24).order_by(Bay.id.asc()).all()
        for det, bay in zip(detections, bays):
            new_status = "occupied" if det.occupied else "vacant"
            if bay.status != new_status and bay.status != "reserved":
                prev = bay.status
                bay.status = new_status
                db.add(
                    Event(
                        bay_id=bay.id,
                        bay_code=bay.code,
                        previous_status=prev,
                        new_status=new_status,
                        source=f"vision:{req.method}",
                        timestamp=datetime.now(timezone.utc),
                    )
                )
        db.commit()
        lot_state = _serialize_lot(db)
        await ws_manager.broadcast(
            {
                "type": "vision_sync",
                "condition": req.condition,
                "method": req.method,
                "accuracy_pct": accuracy,
                "lot": lot_state,
            }
        )

    return {
        "condition": req.condition,
        "method": req.method,
        "seed": seed,
        "accuracy_pct": accuracy,
        "occupied_count": int(np.sum(pred_mask)),
        "vacant_count": int(len(pred_mask) - np.sum(pred_mask)),
        "vision_ms": vision_ms,
        "image_data_url": f"data:image/png;base64,{img_b64}",
        "detections": [
            {
                "bay_id": d.bay_index + 1,
                "occupied": d.occupied,
                "ground_truth": bool(gt_mask[d.bay_index]),
                "confidence": d.confidence,
                "bg_diff": d.bg_diff,
                "edge_density": d.edge_density,
            }
            for d in detections
        ],
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    artifacts = ensure_ml_ready()
    if state.allocation_table is None:
        state.allocation_table = run_allocation_simulation(n_runs=20, arrivals_per_run=400)
    if state.vision_table is None:
        # Run quick 50-frame benchmark for interactive UI; full 200-frame run is in run_experiments.py
        v_table, _ = run_vision_benchmark(n_frames=50, seed=42)
        state.vision_table = v_table
    return {
        "forecasting_table": artifacts.metrics_table,
        "allocation_table": state.allocation_table,
        "vision_table": state.vision_table,
    }


def _ensure_kaggle_ready() -> tuple[Dict[str, Any], List[BaySpec]]:
    if not KAGGLE_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Kaggle CSV not found in data/ folder.")
    if state.kaggle_summary is None:
        state.kaggle_summary = summarize_kaggle_dataset(KAGGLE_CSV_PATH)
    if state.kaggle_spots is None:
        state.kaggle_spots = build_kaggle_50_spots(load_kaggle_df(KAGGLE_CSV_PATH))
    return state.kaggle_summary, state.kaggle_spots


def _serialize_kaggle_spots(spots: List[BaySpec]) -> Dict[str, Any]:
    zones: Dict[str, Dict[str, int]] = {}
    for s in spots:
        z = zones.setdefault(s.section, {"total": 0, "vacant": 0, "occupied": 0, "reserved": 0})
        z["total"] += 1
        z[s.status] = z.get(s.status, 0) + 1
    return {
        "zones": zones,
        "spots": [
            {
                "id": s.id,
                "code": s.code,
                "section": s.section,
                "distance_to_exit": s.distance_to_exit,
                "ev_flag": s.ev_flag,
                "status": s.status,
            }
            for s in spots
        ],
    }


@app.get("/api/kaggle/status")
def get_kaggle_status():
    summary, spots = _ensure_kaggle_ready()
    return {"summary": summary, "snapshot": _serialize_kaggle_spots(spots)}


@app.post("/api/kaggle/allocate")
def allocate_kaggle_spot(req: AllocateRequest):
    _, spots = _ensure_kaggle_ready()
    res = allocate_on_kaggle_snapshot(spots, vehicle_type=req.vehicle_type, algorithm=req.algorithm)
    if not res["ok"]:
        raise HTTPException(status_code=409, detail=res["detail"])
    return {"allocation": res, "snapshot": _serialize_kaggle_spots(spots)}


@app.post("/api/kaggle/reset")
def reset_kaggle_snapshot():
    state.kaggle_spots = build_kaggle_50_spots(load_kaggle_df(KAGGLE_CSV_PATH))
    summary, spots = _ensure_kaggle_ready()
    return {"summary": summary, "snapshot": _serialize_kaggle_spots(spots)}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive; ignore client pings/messages
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
