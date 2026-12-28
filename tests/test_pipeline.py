"""End-to-end tests for all 4 layers of the Smart Parking prototype."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src.allocation import allocate_bay, build_default_60_bays
from src.data_generator import build_lot_geometry, generate_occupancy_dataset, render_simulated_frame
from src.forecasting import train_and_evaluate
from src.main import app
from src.vision import OpenCVBayDetector


def test_synthetic_dataset_shape_and_split():
    df = generate_occupancy_dataset(days=90, seed=42)
    assert len(df) == 4318
    assert df["target_occupancy"].between(0.0, 1.0).all()


def test_random_forest_beats_persistence():
    df = generate_occupancy_dataset(days=90, seed=42)
    artifacts = train_and_evaluate(df=df, seed=42)
    assert artifacts.train_count == 3454
    assert artifacts.test_count == 864
    by_method = {r["method"]: r for r in artifacts.metrics_table}
    rf = by_method["Random Forest, all inputs"]
    persist = by_method["Persistence (last value)"]
    assert rf["mae"] < persist["mae"]
    assert rf["r2"] > 0.90


def test_multi_criteria_protects_special_bays():
    bays = build_default_60_bays()
    decision = allocate_bay(bays, vehicle_type="normal", algorithm="multi_criteria")
    assert decision.bay is not None
    assert not decision.bay.ev_flag
    assert not decision.bay.accessible_flag

    ev_decision = allocate_bay(bays, vehicle_type="ev", algorithm="multi_criteria")
    assert ev_decision.bay is not None and ev_decision.bay.ev_flag

    acc_decision = allocate_bay(bays, vehicle_type="accessible", algorithm="multi_criteria")
    assert acc_decision.bay is not None and acc_decision.bay.accessible_flag


def test_opencv_combined_detector_handles_light_and_shadow():
    geom = build_lot_geometry()
    detector = OpenCVBayDetector(geometry=geom)
    rng = np.random.default_rng(7)
    gt = np.array([i % 2 == 0 for i in range(24)], dtype=bool)
    frame = render_simulated_frame(geom, gt, rng, condition="light_and_shadow")
    preds = detector.detect_frame(frame, method="combined")
    acc = sum(1 for p, g in zip(preds, gt) if p.occupied == g) / len(gt)
    assert acc >= 0.95


def test_fastapi_endpoints_and_websocket_push():
    with TestClient(app) as client:
        r_reset = client.post("/api/reset", json={"mode": "empty"})
        assert r_reset.status_code == 200
        assert r_reset.json()["lot"]["summary"]["vacant"] == 60

        with client.websocket_connect("/ws") as ws:
            r_alloc = client.post(
                "/api/allocate",
                json={"vehicle_type": "ev", "algorithm": "multi_criteria"},
            )
            assert r_alloc.status_code == 200
            alloc_data = r_alloc.json()["allocation"]
            assert alloc_data["ev_flag"] is True

            msg = ws.receive_json()
            assert msg["type"] == "allocation"
            assert msg["lot"]["summary"]["reserved"] == 1

        r_events = client.get("/api/events?limit=5")
        assert r_events.status_code == 200
        assert len(r_events.json()["events"]) >= 1

        r_forecast = client.get("/api/forecast?weather=rain")
        assert r_forecast.status_code == 200
        assert 0.0 <= r_forecast.json()["predicted_30m_pct"] <= 100.0

        r_vision = client.post(
            "/api/vision/simulate",
            json={"condition": "light_and_shadow", "method": "combined", "sync_to_lot": False, "seed": 42},
        )
        assert r_vision.status_code == 200
        assert r_vision.json()["accuracy_pct"] >= 90.0

        r_k_reset = client.post("/api/kaggle/reset")
        assert r_k_reset.status_code == 200
        k_data = r_k_reset.json()
        assert k_data["summary"]["rows"] == 1000
        assert len(k_data["snapshot"]["spots"]) == 50

        r_k_alloc = client.post(
            "/api/kaggle/allocate",
            json={"vehicle_type": "normal", "algorithm": "multi_criteria"},
        )
        assert r_k_alloc.status_code == 200
        assert r_k_alloc.json()["allocation"]["ok"] is True
