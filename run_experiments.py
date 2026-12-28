"""Single-script reproduction of all datasets, models, tables, and figures in the paper.

Run:
    python run_experiments.py
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import cv2
import httpx
import matplotlib
import numpy as np
import uvicorn
import websockets

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.allocation import run_allocation_simulation
from src.data_generator import generate_occupancy_dataset, generate_vision_benchmark_samples
from src.forecasting import train_and_evaluate
from src.vision import run_vision_benchmark

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"


def save_forecast_plot(actual_pct: list[float], pred_pct: list[float], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hours = np.arange(len(actual_pct)) * 0.5
    plt.figure(figsize=(7.2, 3.6), dpi=150)
    plt.plot(hours, actual_pct, label="Actual", linewidth=1.8, color="#2563eb")
    plt.plot(hours, pred_pct, label="Random Forest", linewidth=1.8, linestyle="--", color="#f97316")
    plt.xlabel("Hours (last 48 h of test data)")
    plt.ylabel("Occupancy (%)")
    plt.title("Fig. 3. Actual and Predicted Occupancy (Last 48 Hours of Test Set)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


async def measure_websocket_latency(port: int = 8011, n_clients: int = 50, n_updates: int = 50) -> dict:
    """Measure local WebSocket fan-out latency with 50 simultaneous clients (Table IV)."""
    ws_url = f"ws://127.0.0.1:{port}/ws"
    base_url = f"http://127.0.0.1:{port}"
    latencies_ms: list[float] = []
    status_reqs_ms: list[float] = []
    alloc_reqs_ms: list[float] = []

    clients = [await websockets.connect(ws_url, proxy=None) for _ in range(n_clients)]

    async def reader(ws):
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                recv_ms = time.time() * 1000.0
                msg = json.loads(raw)
                if "server_ts_ms" in msg:
                    latencies_ms.append(max(0.05, recv_ms - msg["server_ts_ms"]))
            except Exception:
                break

    reader_tasks = [asyncio.create_task(reader(c)) for c in clients]

    async with httpx.AsyncClient(base_url=base_url, trust_env=False) as http:
        await http.post("/api/reset", json={"mode": "empty"})
        for i in range(1, n_updates + 1):
            bay_id = ((i - 1) % 60) + 1
            t0 = time.perf_counter()
            await http.post(f"/api/bays/{bay_id}/status", json={"status": "occupied", "source": "bench"})
            status_reqs_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(10):
            t0 = time.perf_counter()
            await http.post("/api/allocate", json={"vehicle_type": "normal", "algorithm": "multi_criteria"})
            alloc_reqs_ms.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.sleep(0.25)
    for c in clients:
        await c.close()
    for t in reader_tasks:
        t.cancel()

    return {
        "clients": n_clients,
        "messages_received": len(latencies_ms),
        "msg_latency_mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "msg_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "msg_latency_max_ms": round(float(np.max(latencies_ms)), 2) if latencies_ms else 0.0,
        "status_req_mean_ms": round(float(np.mean(status_reqs_ms)), 2),
        "alloc_req_mean_ms": round(float(np.mean(alloc_reqs_ms)), 2),
    }


def run_table_iv_benchmark() -> dict:
    from src.main import app

    port = 8011
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until server is ready
    for _ in range(40):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=0.5, trust_env=False)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.15)

    metrics = asyncio.run(measure_websocket_latency(port=port, n_clients=50, n_updates=50))
    server.should_exit = True
    thread.join(timeout=3.0)
    return metrics


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("1. Generating Synthetic Datasets (seed=42)...")
    csv_path = DATA_DIR / "synthetic_occupancy_90d.csv"
    df = generate_occupancy_dataset(days=90, seed=42, save_path=csv_path)
    generate_vision_benchmark_samples(n_frames=5, seed=42, sample_output_dir=DATA_DIR / "vision_samples")
    print(f"   Saved forecasting dataset: {csv_path} ({len(df)} records)")
    print(f"   Saved sample camera frames: {DATA_DIR / 'vision_samples'}")

    print("\n2. Table I — Random Forest Forecasting & Baselines (3,454 train / 864 test)...")
    artifacts = train_and_evaluate(df=df, model_path=MODEL_DIR / "rf_forecaster.pkl", seed=42)
    for row in artifacts.metrics_table:
        print(f"   {row['method']:<28} MAE={row['mae']:>5}  RMSE={row['rmse']:>5}  R2={row['r2']:>5}")
    print("   Feature Importances (%):", artifacts.feature_importances)
    fig3_path = OUTPUT_DIR / "fig3_forecast_48h.png"
    save_forecast_plot(artifacts.test_actual_pct, artifacts.test_pred_pct, fig3_path)
    print(f"   Saved {fig3_path}")

    print("\n3. Table II — Allocation Simulation (20 runs x 400 arrivals, 60 bays)...")
    alloc_rows = run_allocation_simulation(n_runs=20, arrivals_per_run=400)
    for row in alloc_rows:
        print(
            f"   {row['algorithm']:<15} Walk={row['avg_walking_distance_m']}m  "
            f"Imbal={row['section_imbalance']}  Special={row['special_users_suited_pct']}%  "
            f"NormalInSpecial={row['normal_in_special_pct']}%  Unserved={row['unserved_requests']}"
        )

    print("\n4. Table III — OpenCV Bay Detection (200 frames x 24 bays = 4,800 decisions/cond)...")
    vision_table, annotated_sample = run_vision_benchmark(n_frames=200, seed=42)
    for method, conds in vision_table.items():
        print(
            f"   {method:<28} Normal={conds['normal']}%  "
            f"Light={conds['light_change']}%  Light+Shadow={conds['light_and_shadow']}%"
        )
    fig4_path = OUTPUT_DIR / "fig4_vision_detection.png"
    cv2.imwrite(str(fig4_path), annotated_sample)
    print(f"   Saved {fig4_path}")

    print("\n5. Table IV — FastAPI + WebSocket Latency (50 clients, localhost)...")
    ws_metrics = run_table_iv_benchmark()
    print("  ", ws_metrics)

    summary = {
        "table_1_forecasting": artifacts.metrics_table,
        "feature_importances_pct": artifacts.feature_importances,
        "table_2_allocation": alloc_rows,
        "table_3_vision": vision_table,
        "table_4_realtime": ws_metrics,
    }
    summary_path = OUTPUT_DIR / "experiment_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll results saved to {summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
