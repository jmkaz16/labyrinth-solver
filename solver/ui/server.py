"""Local web server of the GUI (FastAPI). It only listens on this computer."""
from __future__ import annotations

import asyncio
import json
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ui import history
from ui.demo import PHOTO as DEMO_PHOTO
from ui.engine import CommandError, Engine

WEB = Path(__file__).with_name("web")
LOCAL = ("127.0.0.1", "localhost", "testserver")
# only these can be asked from the page (camera_opened, for example, is internal)
COMMANDS = {"camera", "port", "refresh", "screen", "guide", "accept_board", "recheck", "map", "check",
            "new_game", "pick", "key", "leave_game", "demo_marble", "stop", "move", "option",
            "reset_options", "job", "stop_job", "gamepad",
            "versus", "versus_start", "versus_input", "versus_leave", "versus_pad"}


def _is_local(headers) -> bool:
    """Another web page open in the browser must not be able to move the platform."""
    def host(text: str) -> str:
        return text.split("//")[-1].rsplit(":", 1)[0]
    origin = headers.get("origin")
    return host(headers.get("host", "")) in LOCAL and (origin is None or host(origin) in LOCAL)


def create_app(engine: Engine) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app):
        yield
        await asyncio.to_thread(engine.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.clients = 0
    app.state.last_client = None             # when the last window was closed

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not _is_local(request.headers):
            return JSONResponse({"error": "only from this computer"}, 403)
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
        """Each message: length of the JSON (4 bytes), JSON, JPEG of the same instant."""
        if not _is_local(ws.headers):
            await ws.close(1008)
            return
        await ws.accept()
        app.state.clients += 1

        async def drain():                        # notices when the window is closed
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        closed = asyncio.create_task(drain())
        version, last_slow = -1, None
        try:
            while not closed.done():
                version, fast, slow, image = await asyncio.to_thread(engine.wait, version)
                data = dict(fast)
                if slow is not last_slow:
                    data["slow"], last_slow = slow, slow
                text = json.dumps(data, separators=(",", ":")).encode()
                await ws.send_bytes(struct.pack("<I", len(text)) + text + image)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            closed.cancel()
            app.state.clients -= 1
            app.state.last_client = time.monotonic()

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
