import os
from pathlib import Path
import sys

# Windows: Media Foundation opens the camera in ~0.5 s instead of ~19 s without hardware
# transforms. Must be set before cv2 is imported (main.py does the same).
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"


def load_config(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict:
    """Carga settings.yaml de forma segura desde cualquier directorio de trabajo."""
    path = Path(settings_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config_section(section: str, updates: dict, settings_path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Actualiza una sección concreta de settings.yaml sin sobrescribir el resto."""
    path = Path(settings_path)
    config = load_config(path)
    config.setdefault(section, {})
    config[section].update(updates)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def open_camera(config: dict, camera_id_override: int | None = None) -> cv2.VideoCapture:
    """Opens the USB camera at 1280x720 and 30 fps.

    Windows: Media Foundation (MSMF) first. With DirectShow this camera ignores the MJPG request
    and sends YUY2, which at 1280x720 only gives 10 fps over USB 2 (measured: 10 fps with DSHOW,
    30 fps with MSMF). DirectShow stays as a fallback.
    Linux (Raspberry Pi): V4L2 first. GStreamer, which OpenCV may try before, ignores some settings."""
    cam_cfg = config.get("camera", {})
    cam_id = int(camera_id_override if camera_id_override is not None else cam_cfg.get("id", 0))
    width, height = int(cam_cfg.get("width", 1280)), int(cam_cfg.get("height", 720))

    backends = {"win32": [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY],
                "linux": [cv2.CAP_V4L2, cv2.CAP_ANY]}.get(sys.platform, [cv2.CAP_ANY])
    for backend in backends:
        cap = cv2.VideoCapture(cam_id, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always the newest frame (less latency)
        ok, frame = cap.read()
        if ok and frame is not None and frame.shape[1] == width and frame.shape[0] == height:
            return cap
        cap.release()
    raise RuntimeError(f"Could not open the USB camera with ID {cam_id} at {width}x{height}.")


def build_hsv_mask(hsv_img: np.ndarray, hsv_range: dict) -> np.ndarray:
    """Genera una máscara binaria uint8 soportando rangos de Hue que cruzan 0/179."""
    h_min, s_min, v_min = hsv_range["h_min"], hsv_range["s_min"], hsv_range["v_min"]
    h_max, s_max, v_max = hsv_range["h_max"], hsv_range["s_max"], hsv_range["v_max"]

    if h_min <= h_max:
        return cv2.inRange(
            hsv_img,
            np.array([h_min, s_min, v_min], dtype=np.uint8),
            np.array([h_max, s_max, v_max], dtype=np.uint8),
        )

    mask1 = cv2.inRange(
        hsv_img,
        np.array([0, s_min, v_min], dtype=np.uint8),
        np.array([h_max, s_max, v_max], dtype=np.uint8),
    )
    mask2 = cv2.inRange(
        hsv_img,
        np.array([h_min, s_min, v_min], dtype=np.uint8),
        np.array([179, s_max, v_max], dtype=np.uint8),
    )
    return cv2.bitwise_or(mask1, mask2)