from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import DEFAULT_SETTINGS_PATH, load_config  # noqa: E402

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO_PARAMS.minMarkerPerimeterRate = 0.015
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

LAST_H: np.ndarray | None = None


def apply_calibration(frame: np.ndarray, config: dict) -> np.ndarray:
    """Retorna el fotograma BGR (1280x720) sin distorsión radial usando config['camera']."""
    cam_cfg = config.get("camera", {})
    mtx = cam_cfg.get("camera_matrix", [])
    dist = cam_cfg.get("dist_coeffs", [])
    if not mtx or not dist:
        return frame

    return cv2.undistort(
        frame,
        np.array(mtx, dtype=np.float32),
        np.array(dist, dtype=np.float32),
    )


def compute_homography(frame: np.ndarray, config: dict) -> np.ndarray:
    """
    Detecta los 4 marcadores ArUco definidos en config['board']['aruco_ids']
    y calcula H hacia config['board']['aruco_dst_pts'].
    """
    global LAST_H
    board_cfg = config["board"]
    marker_ids = board_cfg["aruco_ids"]
    dst_pts = np.array(board_cfg["aruco_dst_pts"], dtype=np.float32)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(gray)

    if ids is not None:
        detected: dict[int, np.ndarray] = {}
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            mid = int(marker_id)
            if mid in marker_ids:
                detected[mid] = marker_corners[0].mean(axis=0)

        if all(mid in detected for mid in marker_ids):
            src_pts = np.array([detected[mid] for mid in marker_ids], dtype=np.float32)
            LAST_H = cv2.getPerspectiveTransform(src_pts, dst_pts)
            return LAST_H

    if LAST_H is not None:
        return LAST_H

    raise RuntimeError(
        f"No se detectaron los 4 marcadores ArUco {marker_ids}. "
        "Verifica iluminación, enfoque y encuadre completo."
    )


def warp_board(frame: np.ndarray, H: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Proyecta el tablero inclinado al lienzo normalizado definido en config['board']."""
    cfg = config if config is not None else load_config(DEFAULT_SETTINGS_PATH)
    board_cfg = cfg["board"]
    canvas_w = int(board_cfg["canvas_width"])
    canvas_h = int(board_cfg["canvas_height"])
    return cv2.warpPerspective(frame, H, (canvas_w, canvas_h))
