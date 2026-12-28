"""One-click launcher for VS Code (press F5) or terminal (`python run_demo.py`).

Starts the FastAPI + WebSocket server at http://127.0.0.1:8000 and opens the dashboard.
"""

import threading
import time
import webbrowser

import uvicorn


def _open_browser_soon() -> None:
    time.sleep(1.8)
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    print("=" * 60)
    print("Smart Parking Prototype starting at http://127.0.0.1:8000")
    print("Press Ctrl+C in this terminal to stop the server.")
    print("=" * 60)
    threading.Thread(target=_open_browser_soon, daemon=True).start()
    uvicorn.run("src.main:app", host="127.0.0.1", port=8000, reload=False)
