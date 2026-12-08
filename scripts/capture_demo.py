"""Capture the running Streamlit demo after its historical metrics render."""

from __future__ import annotations

import asyncio
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from websockets.asyncio.client import connect


ROOT = Path(__file__).resolve().parents[1]
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PORT = 9222
MARKERS = {
    "control": ["APS Control Center", "Choose an inspection capacity", "Frozen policy leaderboard"],
    "planner": ["Inspection Planner", "Ranked inspection queue", "Queue composition"],
    "budget": ["Budget & Cost Lab", "Cost frontier", "Best historical capacity"],
    "arena": ["Model Arena", "Frozen model scorecard", "Precision–recall profiles"],
    "errors": ["Error Explorer", "Find and inspect records", "Rows to display"],
    "quality": ["Sensor Data Observatory", "Missingness map", "Class balance"],
    "studio": ["Batch Scoring Studio", "Priority queue", "Input health"],
    "registry": ["Model Registry", "Frozen decision inventory", "Model card"],
}
PLOTS = {"control": 2, "planner": 1, "budget": 2, "arena": 1,
         "errors": 1, "quality": 2, "studio": 0, "registry": 1}


async def capture(websocket_url: str, output: Path, markers: list[str], expected_plots: int) -> None:
    async with connect(websocket_url, origin=f"http://localhost:{PORT}", max_size=20_000_000) as ws:
        next_id = 0

        async def call(method: str, params: dict | None = None) -> dict:
            nonlocal next_id
            next_id += 1
            request_id = next_id
            await ws.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
            while True:
                message = json.loads(await ws.recv())
                if message.get("id") == request_id:
                    if "error" in message:
                        raise RuntimeError(message["error"])
                    return message.get("result", {})

        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            response = await call("Runtime.evaluate", {
                "expression": "({text: document.body.innerText, plots: document.querySelectorAll('.js-plotly-plot').length})",
                "returnByValue": True})
            state = response.get("result", {}).get("value", {})
            if (all(marker in state.get("text", "") for marker in markers)
                    and "Scania APS fault triage" in state.get("text", "")
                    and state.get("plots", 0) >= expected_plots):
                break
            await asyncio.sleep(1)
        else:
            raise TimeoutError("Demo metrics did not render within 90 seconds")
        await asyncio.sleep(8)
        await call("Runtime.evaluate", {"expression": "Array.from(document.querySelectorAll('button')).find(button => button.textContent.includes(\"Don't show again\"))?.click()"})
        await asyncio.sleep(1)
        image = await call("Page.captureScreenshot", {"format": "png", "fromSurface": True,
                                                     "captureBeyondViewport": False})
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(base64.b64decode(image["data"]))
        print(f"Saved {output} ({output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=list(MARKERS), default="control")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "demo_screenshot.png")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1450)
    args = parser.parse_args()
    if not CHROME.is_file():
        raise SystemExit(f"Chrome not found: {CHROME}")
    command = [str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu",
               "--no-first-run", "--disable-extensions", "--remote-allow-origins=*",
               f"--remote-debugging-port={PORT}", f"--user-data-dir={ROOT / '.chrome-profile-cdp'}",
               f"--window-size={args.width},{args.height}", f"http://localhost:8501/?view={args.view}"]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://localhost:{PORT}/json/list", timeout=1) as response:
                    pages = json.load(response)
                page = next(page for page in pages if page.get("type") == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.5)
        else:
            raise TimeoutError("Chrome debugging endpoint did not start")
        asyncio.run(capture(page["webSocketDebuggerUrl"], args.output, MARKERS[args.view], PLOTS[args.view]))
    finally:
        process.terminate()


if __name__ == "__main__":
    main()
