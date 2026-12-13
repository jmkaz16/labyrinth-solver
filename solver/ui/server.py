"""Web server of the GUI (FastAPI). It only accepts this computer, or also the local network when
gui.py is started with --host (Raspberry Pi, docs/raspberry-pi.md)."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ui import history
from ui.demo import PHOTO as DEMO_PHOTO
from ui.engine import CommandError, Engine

WEB = Path(__file__).with_name("web")
LOCAL = ("127.0.0.1", "localhost", "testserver")
IN_FLIGHT = 2                   # messages sent and not yet received by the page: no old images on a slow Wi-Fi
ALONE_S = 3.0                   # network mode: without any page for this long, everything stops
# only these can be asked from the page (camera_opened, for example, is internal)
COMMANDS = {"camera", "port", "refresh", "screen", "guide", "accept_board", "recheck", "map", "check",
            "new_game", "pick", "key", "leave_game", "demo_marble", "stop", "move", "option",
            "reset_options", "job", "stop_job", "gamepad",
            "versus", "versus_start", "versus_input", "versus_leave", "versus_pad"}


def _our_name(host: str) -> bool:
    """Names of this computer in the local network: private IP, stewart.local, stewart or stewart.lan."""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_link_local
    except ValueError:
        name = socket.gethostname().lower().split(".")[0]
        return host.endswith(".local") or host in (name, name + ".lan", name + ".home")


def _allowed(headers, network: bool = False) -> bool:
    """Another web page open in the browser must not be able to move the platform."""
    try:
        here = urlsplit("//" + headers.get("host", ""))
        origin = urlsplit(headers["origin"]) if "origin" in headers else None
        host = here.hostname or ""
        if host not in LOCAL and not (network and _our_name(host)):
            return False
        if origin is None:
            return True
        return origin.hostname in LOCAL if host in LOCAL else origin.netloc.lower() == here.netloc.lower()
    except ValueError:
        return False


def create_app(engine: Engine, network: bool = False) -> FastAPI:
    """network: pages of other computers are accepted, and everything stops if they all disappear."""

    async def watch_pages():
        told = None
        while True:
            await asyncio.sleep(0.25)
            seen = app.state.seen
            if seen is None or seen == told or time.monotonic() - seen < ALONE_S:
                continue
            try:
                await asyncio.to_thread(engine.call, "alone", {})
                told = seen
            except Exception:                    # the loop is busy: try again
                pass

    @asynccontextmanager
    async def lifespan(app):
        watcher = asyncio.create_task(watch_pages()) if network else None
        yield
        if watcher:
            watcher.cancel()
        await asyncio.to_thread(engine.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.clients = 0
    app.state.seen = None                    # last sign of life of any page
    app.state.last_client = None             # when the last window was closed

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not _allowed(request.headers, network):
            return JSONResponse({"error": "address not allowed"}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/ping")
    def ping():
        return {"app": "labyrinth-solver"}

    @app.post("/api/{name}")
    async def command(name: str, request: Request):
        if name not in COMMANDS:
            return JSONResponse({"error": "unknown command"}, 404)
        if "application/json" not in request.headers.get("content-type", ""):
            return JSONResponse({"error": "JSON expected"}, 415)
        try:
            args = await request.json()
            result = await asyncio.to_thread(engine.call, name, args if isinstance(args, dict) else {})
            return {"ok": True, "result": result}
        except CommandError as e:
            return JSONResponse({"error": str(e)}, 409)
        except (TypeError, ValueError) as e:
            return JSONResponse({"error": str(e)}, 400)
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, 500)

    @app.get("/api/map.jpg")
    def map_image():
        data = engine.map_image()
        return Response(data, media_type="image/jpeg") if data else Response(status_code=404)

    @app.get("/api/runs")
    def runs():
        return history.list_runs(engine.log_dir)

    def _run_path(name: str) -> Path | None:
        path = engine.log_dir / name
        return path if history.NAME.match(name) and path.is_file() else None

    @app.get("/api/runs/{name}")
    def run(name: str):
        path = _run_path(name)
        return history.read_run(path) if path else Response(status_code=404)

    @app.get("/api/runs/{name}/csv")
    def run_csv(name: str):
        path = _run_path(name)
        return FileResponse(path, filename=name, media_type="text/csv") if path else Response(status_code=404)

    @app.get("/api/runs/{name}/board.jpg")
    def run_board(name: str):
        path = _run_path(name)
        if path is None:
            return Response(status_code=404)
        photo = path.with_name(path.stem + "_board.png")
        if photo.is_file():
            return FileResponse(photo, media_type="image/png")
        return FileResponse(DEMO_PHOTO) if name.startswith("demo_") else Response(status_code=404)

    @app.websocket("/ws")
    async def live(ws: WebSocket):
        """Each message: length of the JSON (4 bytes), JSON, JPEG of the same instant. The page answers
        every one, so a slow network skips images instead of showing old ones."""
        if not _allowed(ws.headers, network):
            await ws.close(1008)
            return
        await ws.accept()
        app.state.clients += 1
        app.state.seen = time.monotonic()
        pending, gone, news = 0, False, asyncio.Event()

        async def listen():                       # answers, and notices when the window is closed
            nonlocal pending, gone
            try:
                while (await ws.receive())["type"] != "websocket.disconnect":
                    pending = max(0, pending - 1)
                    app.state.seen = time.monotonic()
                    news.set()
            finally:
                gone = True
                news.set()
        listener = asyncio.create_task(listen())
        version, last_slow = -1, None
        try:
            while not gone:
                if pending >= IN_FLIGHT:
                    news.clear()
                    await news.wait()
                    continue
                version, fast, slow, image = await asyncio.to_thread(engine.wait, version)
                data = dict(fast)
                if slow is not last_slow:
                    data["slow"], last_slow = slow, slow
                text = json.dumps(data, separators=(",", ":")).encode()
                pending += 1
                await ws.send_bytes(struct.pack("<I", len(text)) + text + image)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            listener.cancel()
            app.state.clients -= 1
            app.state.last_client = time.monotonic()

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
