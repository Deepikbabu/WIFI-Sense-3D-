#!/usr/bin/env python3
"""Wi-FiSense 3D backend: streams inference messages and CSI rows to the dashboard.

    venv/bin/python backend/api.py --source simulated            # no ESP32 needed (SIMULATED)
    venv/bin/python backend/api.py --source serial --model models/own_random_forest.pkl

Then open http://<pi-address>:8000/ on a phone or laptop on the same network.

WebSocket endpoints:
    /ws      inference messages (~10 per second), format as in CLAUDE.md + "simulated"
    /ws/csi  {"rows": [[52 amplitudes], ...]} batches for the heat map
HTTP:
    /api/status  source, client counts, buzzer state, last message
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from buzzer import FallBuzzer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "dashboard"
RATE_HZ = 10.0


class Hub:
    """Runs the 10 Hz loop and fans messages out to WebSocket clients."""

    def __init__(self, source, buzzer: FallBuzzer):
        self.source = source
        self.buzzer = buzzer
        self.inference_clients: set[asyncio.Queue] = set()
        self.csi_clients: set[asyncio.Queue] = set()
        self.last_msg: dict | None = None
        self.sent = 0

    async def run(self):
        period = 1.0 / RATE_HZ
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while True:
            msg, rows = await asyncio.to_thread(self.source.step)
            self.last_msg = msg
            self.buzzer.update(bool(msg.get("fall_alert")))
            self._publish(self.inference_clients, msg)
            if rows:
                self._publish(self.csi_clients, {"rows": rows, "simulated": msg.get("simulated")})
            self.sent += 1
            next_t += period
            await asyncio.sleep(max(0.0, next_t - loop.time()))
            if loop.time() - next_t > 1.0:  # fell far behind: resync instead of bursting
                next_t = loop.time()

    @staticmethod
    def _publish(clients: set, item):
        for q in list(clients):
            if q.full():  # slow client: drop its oldest item rather than block everyone
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            q.put_nowait(item)


def create_app(source, buzzer: FallBuzzer | None = None) -> FastAPI:
    hub = Hub(source, buzzer or FallBuzzer(enabled=False))

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(hub.run())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            source.close()
            hub.buzzer.close()

    app = FastAPI(title="Wi-FiSense 3D", lifespan=lifespan)
    app.state.hub = hub

    async def serve(ws: WebSocket, clients: set):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=20)
        clients.add(q)
        try:
            while True:
                await ws.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.discard(q)

    @app.websocket("/ws")
    async def ws_inference(ws: WebSocket):
        await serve(ws, hub.inference_clients)

    @app.websocket("/ws/csi")
    async def ws_csi(ws: WebSocket):
        await serve(ws, hub.csi_clients)

    @app.get("/api/status")
    def status():
        return JSONResponse({
            "source": type(source).__name__,
            "simulated": bool(getattr(source, "simulated", False)),
            "rate_hz": RATE_HZ,
            "messages_sent": hub.sent,
            "clients": {"inference": len(hub.inference_clients), "csi": len(hub.csi_clients)},
            "buzzer": {"available": hub.buzzer.available, "reason": hub.buzzer.reason,
                       "pin": hub.buzzer.pin},
            "last_message": hub.last_msg,
        })

    if DASHBOARD.is_dir():
        @app.get("/")
        def index():
            return FileResponse(DASHBOARD / "index.html")

        app.mount("/static", StaticFiles(directory=DASHBOARD), name="static")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["simulated", "serial"], default="simulated")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--model", default=None, help="joblib model bundle for --source serial")
    ap.add_argument("--receiver-id", default="esp32_rx_01")
    ap.add_argument("--buzzer-pin", type=int, default=17)
    ap.add_argument("--no-buzzer", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--http-port", type=int, default=8000)
    args = ap.parse_args()

    if args.source == "simulated":
        from simulator import SimulatedSource
        source = SimulatedSource(receiver_id=args.receiver_id)
        print("*** SIMULATED DATA: not real sensor output ***")
    else:
        from live import LiveSource
        source = LiveSource(args.port, args.baud, args.model, receiver_id=args.receiver_id)
    buzzer = FallBuzzer(args.buzzer_pin, enabled=not args.no_buzzer)
    print(f"Buzzer on GPIO {args.buzzer_pin}: {'ready' if buzzer.available else buzzer.reason}")

    import uvicorn
    uvicorn.run(create_app(source, buzzer), host=args.host, port=args.http_port, log_level="info")


if __name__ == "__main__":
    main()
