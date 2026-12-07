from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solver"))
from utils import DEFAULT_SETTINGS_PATH, load_config, open_camera, save_config_section  # noqa: E402


def calibrate_camera(
    camera_id: int,
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Captura vistas de un patrón de ajedrez (9x6 esquinas interiores) a la resolución
    final (1280x720), calcula los parámetros intrínsecos y los guarda en settings.yaml.
    """
    config = load_config(DEFAULT_SETTINGS_PATH)
    cap = open_camera(config, camera_id_override=camera_id)

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size_mm

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    print("Pulsa [ESPACIO] para capturar muestra (mínimo 15). Pulsa [ENTER] para calibrar. [ESC] para salir.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Detección rápida a mitad de escala + refinamiento subpíxel a 1280x720 completo
            small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
            found, corners = cv2.findChessboardCorners(
                small,
                pattern_size,
                None,
                flags=cv2.CALIB_CB_FAST_CHECK,
            )

            display = frame.copy()
            corners_refined = None
            if found:
                corners *= 2.0
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                cv2.drawChessboardCorners(display, pattern_size, corners_refined, found)

            cv2.putText(
                display,
                f"Muestras: {len(obj_points)} (Min: 15) | [ESPACIO] Capturar | [ENTER] Calibrar",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Calibracion de Lente (1280x720)", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found and corners_refined is not None:
                obj_points.append(objp)
                img_points.append(corners_refined)
                print(f"[OK] Muestra {len(obj_points)} guardada.")
            elif key == 13 and len(obj_points) >= 10:  # ENTER
                break
            elif key == 27:  # ESC
                raise KeyboardInterrupt("Calibración de lente cancelada.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    actual_h, actual_w = gray.shape[:2]
    rms_error, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (actual_w, actual_h), None, None
    )
    print(f"[OK] Calibración completada ({actual_w}x{actual_h}). Error RMS: {rms_error:.4f} px")
    if rms_error > 0.5:
        print("[AVISO] El error RMS es > 0.5 px. Repite evitando reflejos o desenfoque.")

    save_config_section(
        "camera",
        {
            "id": int(camera_id),
            "width": int(actual_w),
            "height": int(actual_h),
            "rms_error": round(float(rms_error), 4),
            "camera_matrix": camera_matrix.tolist(),
            "dist_coeffs": dist_coeffs.tolist(),
        },
        DEFAULT_SETTINGS_PATH,
    )
    print(f"[OK] Parámetros guardados en {DEFAULT_SETTINGS_PATH}")
    return camera_matrix, dist_coeffs


if __name__ == "__main__":
    cfg = load_config(DEFAULT_SETTINGS_PATH)
    cam_id = int(cfg.get("camera", {}).get("id", 0))
    calibrate_camera(camera_id=cam_id)