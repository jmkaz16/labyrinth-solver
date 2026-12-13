"""Programs launched from the Lab screen: the tests and the tools with their own window."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULT = re.compile(r"\.\.\. (ok|FAIL|ERROR|skipped.*)$")
COMMANDS = {                                    # name -> (arguments, needs the port)
    "unit": (["-m", "unittest", "discover", "-s", "tests", "-v"], False),
    "serial": (["tests/test_serial_link.py"], True),
    "colors": (["tools/colors_tuner.py"], False),
    "lens": (["tools/calibrate_lens.py"], False),
    "fingers": (["tests/test_door_selector.py", "--live"], False),
    "tracker": (["tests/test_ball_tracker.py", "--live"], False),
}
WINDOWED = ("colors", "lens", "fingers", "tracker")          # they open their own window


class Job:
    """One subprocess; its output is followed from the GUI."""

    def __init__(self, name: str, port: str | None = None):
        args, needs_port = COMMANDS[name]
        if needs_port:
            args = args + ["--port", port or ""]
        self.name, self.lines, self.passed, self.failed = name, [], 0, 0
        self.ran: int | None = None
        self.code: int | None = None
        env = dict(os.environ, PYTHONPATH=str(REPO / "solver"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen([sys.executable, *args], cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            self.lines.append(line)
            del self.lines[:-400]
            if m := RESULT.search(line):
                self.passed += m[1] == "ok"
                self.failed += m[1] in ("FAIL", "ERROR")
            if line.lstrip().startswith("[PASS]"):
                self.passed += 1
            if line.lstrip().startswith("[FAIL]"):
                self.failed += 1
            if m := re.match(r"Ran (\d+) tests?", line):
                self.ran = int(m[1])
        self.code = self.proc.wait()

    @property
    def running(self) -> bool:
        return self.code is None

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()

    def state(self) -> dict:
        return dict(name=self.name, running=self.running, code=self.code, passed=self.passed,
                    failed=self.failed, ran=self.ran, tail=self.lines[-14:])
