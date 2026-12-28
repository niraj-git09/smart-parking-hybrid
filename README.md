# Smart Parking Prototype (Hybrid Cloud & ML)

Working prototype for the IEEE paper:
**"Hybrid Cloud and Machine Learning Framework for Automated Parking Allocation, Occupancy Analysis, and Real-Time Availability Detection"**

---

## How to Run in VS Code

1. Open **VS Code** → **File** → **Open Folder...** → choose `C:\Capstone_Project`.
2. Press **`F5`** (or run `python run_demo.py` in the VS Code Terminal).
3. Your browser opens **`http://127.0.0.1:8000`** with 5 clear tabs:
   - **Tab 1 — Live Lot & Allocation:** 60 bays (Sections A, B, C), Normal / EV / Accessible assignment, live WebSocket sync.
   - **Tab 2 — Camera Detection (OpenCV):** 24-bay simulated camera detection under Normal, Brightness Change, and Shadow.
   - **Tab 3 — Occupancy Forecast (ML):** Random Forest 30-min forecast, 48-hour chart, feature importance, and Tables I–III.
   - **Tab 4 — Activity Log (SQLite):** Every change saved in `data/smart_parking.db`.
   - **Tab 5 — Kaggle Dataset Check:** Separate check of `IIoT_Smart_Parking_Management.csv` (1,000 rows, 50 spots).

---

## Terminal Commands

| Command | Purpose |
|---|---|
| `python run_demo.py` | Start server & open live dashboard |
| `python run_experiments.py` | Re-generate datasets, trained model, Tables I–IV & Figs. 3–4 |
| `python -m pytest -v` | Run automated tests for all modules |

---

## Simple File Guide

- `src/data_generator.py` — Creates the 90-day occupancy CSV (`4,318` rows) & 24-bay test images.
- `src/vision.py` — Layer 1: OpenCV background subtraction, Canny edges, and brightness-corrected combined detector.
- `src/database.py` — Layer 2: SQLite tables `Bay` and `Event` via SQLAlchemy.
- `src/forecasting.py` — Layer 3a: Time sin/cos features + Random Forest (`100` trees, `max_depth=14`).
- `src/allocation.py` — Layer 3b: Multi-Criteria bay scoring formula (`Score = -1.0·d + 40·v - 60·p`).
- `src/kaggle_analysis.py` — External Kaggle 50-spot snapshot analyzer & allocator.
- `src/main.py` — Layer 2 & 4: FastAPI REST server + WebSocket live updates.
- `static/` — Dashboard HTML, CSS, and JavaScript.
- `VIVA_QA_AND_DATASET_GUIDE.md` — Short spoken answers for viva questions.
