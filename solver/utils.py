from pathlib import Path
import cv2
import numpy as np
import yaml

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
    """Abre la cámara USB a la resolución final (1280x720)."""
    cam_cfg = config.get("camera", {})
    cam_id = int(camera_id_override if camera_id_override is not None else cam_cfg.get("id", 0))

    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara USB con ID {cam_id}.")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 720)))
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap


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