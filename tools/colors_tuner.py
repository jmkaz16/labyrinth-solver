from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solver"))
from utils import DEFAULT_SETTINGS_PATH, build_hsv_mask, load_config, open_camera, save_config_section  # noqa: E402
from vision.homography import compute_homography, apply_calibration, warp_board  # noqa: E402


def save_hsv_ranges(settings_path: str, hsv_ranges: dict) -> None:
    """Persiste los diccionarios HSV calibrados en settings.yaml (firma del contrato)."""
    save_config_section("hsv_ranges", hsv_ranges, Path(settings_path))


def compute_hsv_stats(
    hsv_roi: np.ndarray,
    margin_h: int = 8,
    margin_sv: int = 25,
    p_low: float = 5.0,
    p_high: float = 95.0,
) -> dict:
    h = hsv_roi[:, :, 0].astype(np.float32)
    s = hsv_roi[:, :, 1].astype(np.float32)
    v = hsv_roi[:, :, 2].astype(np.float32)

    angles = h * (2.0 * np.pi / 180.0)
    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    h_mean = mean_angle * (180.0 / (2.0 * np.pi))

    diff = ((h - h_mean + 90.0) % 180.0) - 90.0
    h_low = (h_mean + np.percentile(diff, p_low) - margin_h) % 180.0
    h_high = (h_mean + np.percentile(diff, p_high) + margin_h) % 180.0

    s_p_low, s_p_high = np.percentile(s, [p_low, p_high])
    v_p_low, v_p_high = np.percentile(v, [p_low, p_high])

    return {
        "h_mean": round(float(h_mean), 1),
        "s_mean": round(float(np.mean(s)), 1),
        "v_mean": round(float(np.mean(v)), 1),
        "range": {
            "h_min": int(round(h_low)),
            "s_min": int(max(0, round(s_p_low - margin_sv))),
            "v_min": int(max(0, round(v_p_low - margin_sv))),
            "h_max": int(round(h_high)),
            "s_max": int(min(255, round(s_p_high + margin_sv))),
            "v_max": int(min(255, round(v_p_high + margin_sv))),
        },
    }


def select_box(window_name: str, frame: np.ndarray):
    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    x, y, w, h = roi
    return (x, y, w, h) if (w >= 4 and h >= 4) else None


def select_pixels(window_name: str, frame: np.ndarray, hsv: np.ndarray):
    """Two boxes (e.g. the colour in light and in shadow): the range covers the pixels of both.
    ENTER/ESC without a box on the second one uses only the first."""
    parts = []
    for i in (1, 2):
        box = select_box(f"{window_name} ({i}/2)", frame)
        if box is None:
            break
        x, y, w, h = box
        parts.append(hsv[y:y+h, x:x+w].reshape(-1, 1, 3))
    return np.concatenate(parts) if parts else None


def main():
    config = load_config(DEFAULT_SETTINGS_PATH)
    cap = open_camera(config)

    samples: dict[str, dict] = {}
    preview_key: str | None = None

    print("\n--- CALIBRADOR DE COLORES HSV (1280x720 -> 640x661) ---")
    print("  [F] -> Suelo blanco (floor_white)")
    print("  [M] -> Canica oscura (ball_dark)")
    print("  [B] -> Canica verde (ball_green)")
    print("  [R] -> Paredes interiores rojas A* (wall_inner_red)")
    print("  [U] -> Paredes exteriores azul oscuro (wall_outer_blue)")
    print("  Cada color: 2 recuadros (p.ej. con luz y en sombra), ENTER tras cada uno")
    print("  [G] -> GUARDAR en settings.yaml | [ESC/Q] -> Salir\n")

    try:
        while True:
            ret, raw = cap.read()
            if not ret:
                break

            frame = apply_calibration(raw, config)
            try:
                H = compute_homography(frame, config)
                frame = warp_board(frame, H)
            except RuntimeError:
                pass  # Si aún no están los 4 ArUco visibles, permite muestrear sobre el frame sin rectificar

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            display = frame.copy()

            lines = [
                f"[F] Suelo: {'OK' if 'floor_white' in samples else '--'} | [M] Bola: {'OK' if 'ball_dark' in samples else '--'}",
                f"[R] Pared Roja: {'OK' if 'wall_inner_red' in samples else '--'} | [U] Pared Azul: {'OK' if 'wall_outer_blue' in samples else '--'} | [B] Canica verde: {'OK' if 'ball_green' in samples else '--'}",
                f"Vista: {preview_key or 'NINGUNA'} | [G] Guardar | [ESC] Salir",
            ]
            for idx, txt in enumerate(lines):
                cv2.putText(display, txt, (12, 26 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            cv2.imshow("Calibracion HSV", display)

            if preview_key and preview_key in samples:
                mask = build_hsv_mask(hsv, samples[preview_key])
                cv2.imshow("Mascara Tiempo Real", mask)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("f"):
                pix = select_pixels("Selecciona suelo blanco", frame, hsv)
                if pix is not None:
                    rng = compute_hsv_stats(pix, margin_sv=30)["range"]
                    rng.update({"h_min": 0, "h_max": 179, "s_min": 0, "v_max": 255})
                    samples["floor_white"] = rng
                    preview_key = "floor_white"
            elif key == ord("m"):
                pix = select_pixels("Selecciona interior canica (sin reflejo)", frame, hsv)
                if pix is not None:
                    rng = compute_hsv_stats(pix, margin_h=10, margin_sv=12, p_high=80.0)["range"]
                    rng.update({"h_min": 0, "h_max": 179, "s_min": 0, "v_min": 0, "s_max": 255})
                    samples["ball_dark"] = rng
                    preview_key = "ball_dark"
            elif key == ord("b"):
                pix = select_pixels("Select the green marble (inside, no highlight)", frame, hsv)
                if pix is not None:
                    rng = compute_hsv_stats(pix, margin_h=8, margin_sv=40)["range"]
                    rng.update({"s_max": 255, "v_max": 255})
                    samples["ball_green"] = rng
                    preview_key = "ball_green"
            elif key == ord("r"):
                pix = select_pixels("Selecciona pared interior roja", frame, hsv)
                if pix is not None:
                    samples["wall_inner_red"] = compute_hsv_stats(pix)["range"]
                    preview_key = "wall_inner_red"
            elif key == ord("u"):
                pix = select_pixels("Selecciona pared exterior azul oscuro", frame, hsv)
                if pix is not None:
                    samples["wall_outer_blue"] = compute_hsv_stats(pix)["range"]
                    preview_key = "wall_outer_blue"
            elif key == ord("g") and samples:
                save_hsv_ranges(str(DEFAULT_SETTINGS_PATH), samples)
                print(f"[OK] Guardadas {len(samples)} clases HSV en {DEFAULT_SETTINGS_PATH}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()