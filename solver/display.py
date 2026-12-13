"""Is there a screen? The Raspberry Pi runs without one (docs/raspberry-pi.md)."""
from __future__ import annotations

import os
import sys

NO_WINDOWS = "This computer has no screen: run it on a PC with the camera"


def has_display() -> bool:
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def can_show_windows() -> bool:
    """False also with opencv-python-headless, where cv2.imshow always fails."""
    import cv2
    return has_display() and bool(cv2.currentUIFramework())
