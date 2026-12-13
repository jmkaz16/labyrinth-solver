"""Graphical interface of the labyrinth solver.

    python solver/gui.py                 # opens the window (or double click on labyrinth.bat)
    python solver/gui.py --demo          # everything simulated: no camera, no Arduino
    python solver/gui.py --no-window     # only the server, open http://127.0.0.1:8770 yourself
    python solver/gui.py --host 0.0.0.0  # Raspberry Pi: used from another computer of the network

The window is a web page served only to this computer, unless --host is given. Closing it levels the
platform and ends the program. With --host the program stays on, and only stops what is moving.
Nothing is connected until it is chosen in the top bar.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # fast camera open (utils.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from display import has_display  # noqa: E402

PORT = 8770
CLOSE_AFTER_S = 6.0             # a page reload reconnects well before this


def open_window(url: str) -> None:
    """App window (no tabs or address bar) with Edge or Chrome; otherwise the default browser."""
    folders = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    names = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")
    paths = [Path(f) / n for n in names for f in folders if f]
    found = (next((str(p) for p in paths if p.is_file()), None) or shutil.which("google-chrome")
             or shutil.which("chromium"))
    if found:
        subprocess.Popen([found, f"--app={url}", "--window-size=1440,900"])
    else:
        webbrowser.open(url)


def already_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/ping", timeout=0.5) as r:
            return b"labyrinth-solver" in r.read()
    except OSError:
        return False


def network_urls(host: str, port: int) -> list[str]:
    """Addresses to type in the other computer."""
    if host not in ("0.0.0.0", "::"):
        return [f"http://{host}:{port}"]
    urls = [f"http://{socket.gethostname().split('.')[0]}.local:{port}"]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))         # sends nothing: only chooses the network card
            urls.append(f"http://{s.getsockname()[0]}:{port}")
        except OSError:                              # no network yet
            pass
    return urls


def main() -> int:
    ap = argparse.ArgumentParser(description="Labyrinth solver GUI")
    ap.add_argument("--demo", action="store_true", help="start with the simulated camera and Arduino")
    ap.add_argument("--no-window", action="store_true", help="do not open the window nor stop when it closes")
    ap.add_argument("--port", type=int, default=PORT, help=f"web port (default {PORT})")
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 = also from other computers of the local network, without window")
    args = ap.parse_args()
    network = args.host not in ("127.0.0.1", "localhost")
    if network or not has_display():
        args.no_window = True
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::', 'localhost') else args.host}:{args.port}"
    if already_running(url):
        print(f"The GUI is already running: {url}")
        if not args.no_window:
            open_window(url)
        return 0
    try:
        import uvicorn
        import websockets  # noqa: F401  (used by uvicorn)
        from ui.engine import Engine
        from ui.server import create_app
    except ModuleNotFoundError as e:
        print(f"Missing module: {e.name}. Run:  pip install -r requirements.txt")
        return 1

    engine = Engine()
    engine.start()
    if args.demo:
        engine.call("camera", {"id": "demo"})
    app = create_app(engine, network)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning",
                                           timeout_graceful_shutdown=2, ws_ping_interval=5 if network else 20,
                                           ws_ping_timeout=10 if network else 20))

    def watch():
        while not server.started:
            time.sleep(0.05)
        print(f"Labyrinth GUI at {'  or  '.join(network_urls(args.host, args.port)) if network else url}"
              "  (Ctrl+C to stop)")
        if args.no_window:
            return
        open_window(url)
        while not server.should_exit:
            time.sleep(0.5)
            last = app.state.last_client
            if app.state.clients == 0 and last is not None and time.monotonic() - last > CLOSE_AFTER_S:
                server.should_exit = True

    # uvicorn stops on SIGTERM (systemd) and then raises it again: it must not skip engine.close()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    threading.Thread(target=watch, daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()                       # levels the platform and frees camera and port
    return 0


if __name__ == "__main__":
    sys.exit(main())
