"""
vision/map_builder.py  ·  Mapas de ocupación (SPEC §2 y §6)

Se ejecuta UNA vez en STATE 0: INIT, con el tablero SIN canica, sobre la imagen rectificada
640x661 px que devuelve warp_board().

    build_occupancy_grid(warped_frame, config) -> grid              # A* del LABERINTO
    build_return_grid(warped_frame, config)    -> grid_return       # A* del RETORNO
    find_openings(warped_frame, config)        -> [(x, y), ...]     # huecos del marco

El tablero tiene dos zonas:
  - Laberinto: el cuadrado de paredes rojas (wall_inner_red). Se localiza solo, como el rectángulo
    que envuelve todas las paredes rojas. build_occupancy_grid hace "zoom" a ese cuadrado:
    todo lo de fuera es obstáculo, así el A* nunca ataja por el camino exterior.
  - Retorno: el carril exterior entre el cuadrado rojo y las paredes azules (wall_outer_blue).
    build_return_grid deja libre solo ese carril y los huecos del marco del laberinto (las
    "puertas" entre las dos zonas), así el A* de vuelta nunca entra en el laberinto.

Entrada y salida son huecos del marco (find_openings). La idea final es que se elijan señalando
con el dedo: primero la entrada y luego la salida; para la siguiente vuelta se señala una entrada
nueva y la canica vuelve por el retorno desde la salida anterior:
    path        = plan_path(grid,        entrada_px, salida_px)
    path_return = plan_path(grid_return, salida_px,  nueva_entrada_px)

Codificación de las rejillas (SPEC §2): uint8 (132, 128), grid[fila_y, col_x],
    0 = suelo libre: todo lo que no es pared (la cámara real ve el suelo NEGRO; también vale blanco)
    1 = obstáculo: paredes rojas y azules dilatadas board.wall_inflation_px (laberinto) o
        board.return_inflation_px (retorno; por defecto igual que el laberinto), exterior del marco,
        zonas de los ArUco y la zona que no corresponde a esa rejilla.
Cada celda toma el valor del píxel central de su bloque de grid_cell_px x grid_cell_px.
"""
from __future__ import annotations

import cv2
import numpy as np

from utils import build_hsv_mask

# Lado de los marcadores ArUco según SPEC §2 (~11.5 mm). No figura en settings.yaml.
ARUCO_SIZE_MM = 11.5


# ---------------------------------------------------------------------------------------------
# Segmentación común
# ---------------------------------------------------------------------------------------------
def _px_per_mm(config: dict) -> float:
    b = config["board"]
    pts = np.asarray(b["aruco_dst_pts"], dtype=float)
    return (pts[:, 0].max() - pts[:, 0].min()) / float(b["width_mm"])


def _board_region_mask(config: dict) -> np.ndarray:
    """True dentro del marco exterior (rectángulo de aruco_dst_pts) y fuera de los ArUco.
    Con board.aruco_mask: false (tablero sin marcadores) no se tapan las esquinas.
    En cada esquina se enmascara un cuadrado centrado de lado 2 x ArUco, que cubre el marcador
    tanto si el punto de destino es su centro como si es su esquina exterior."""
    b = config["board"]
    H, W = int(b["canvas_height"]), int(b["canvas_width"])
    pts = np.asarray(b["aruco_dst_pts"], dtype=float)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    region = np.zeros((H, W), dtype=bool)
    region[int(round(y_min)):int(round(y_max)) + 1, int(round(x_min)):int(round(x_max)) + 1] = True
    if not b.get("aruco_mask", True):          # tablero sin ArUco: no se tapan las esquinas
        return region
    half = int(np.ceil(ARUCO_SIZE_MM * _px_per_mm(config)))
    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))
        region[max(yi - half, 0):yi + half + 1, max(xi - half, 0):xi + half + 1] = False
    return region


def _segment(warped_frame: np.ndarray, config: dict, inflation_px: int | None = None,
             board_region: bool = True, require_white: bool = False) -> dict:
    """Máscaras en px: suelo libre, paredes rojas y obstáculos ya dilatados.

    Las PAREDES se detectan por color (rojo y azul) y el suelo es todo lo demás dentro del marco.
    Así vale para el suelo negro que ve la cámara real y para el suelo blanco de los dibujos; no se
    usa hsv_ranges.floor_white. Limpieza para imágenes de cámara:
      - se descartan manchas de color de menos de (grosor de pared)^2 px (ruido, reflejos);
      - un cierre morfológico de medio grosor de pared tapa cortes pequeños en las líneas
        (brillos) sin cerrar huecos reales, que miden al menos el diámetro de la canica.
    """
    b, hsv_r = config["board"], config["hsv_ranges"]
    H, W = int(b["canvas_height"]), int(b["canvas_width"])
    if warped_frame is None or warped_frame.shape[:2] != (H, W):
        got = None if warped_frame is None else warped_frame.shape[:2][::-1]
        raise ValueError(f"map_builder: se esperaba la imagen rectificada {W}x{H}, llega {got}.")

    hsv = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2HSV)
    band = _wall_band_px(config)
    red = _clean_walls(build_hsv_mask(hsv, hsv_r["wall_inner_red"]) > 0, band)
    blue = _clean_walls(build_hsv_mask(hsv, hsv_r["wall_outer_blue"]) > 0, band)
    if not board_region:          # return lane: the outer wall is also known from the geometry
        blue |= _known_outer_wall(blue.shape, config)

    free = ~(red | blue)
    if board_region:              # laberinto y huecos: dentro del rectángulo de aruco_dst_pts
        free &= _board_region_mask(config)
    if require_white:             # RETORNO: además, el suelo tiene que ser BLANCO o GRIS (sombras).
        # Se usa la saturación de hsv_ranges.floor_white (poco color), pero con un brillo mínimo más
        # bajo, board.return_floor_v_min (80 si no está en el yaml): así las sombras grises cuentan
        # como suelo y lo casi negro (franja negra de la homografía, cables) no.
        # Lo que no es blanco ni gris (mesa, rotulador...) cuenta como pared. Se quitan las motas
        # pequeñas (ruido) para que no cierren el carril.
        floor_range = dict(hsv_r["floor_white"])
        floor_range["v_min"] = int(b.get("return_floor_v_min", 80))
        not_white = _clean_walls(build_hsv_mask(hsv, floor_range) == 0, band)
        free &= ~not_white

    r = int(b["wall_inflation_px"] if inflation_px is None else inflation_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inflated = cv2.dilate((~free).astype(np.uint8), kernel) > 0
    return {"free": free, "red": red, "blue": blue, "inflated": inflated}


def _known_outer_wall(shape: tuple[int, int], config: dict) -> np.ndarray:
    """Dark blue outer wall drawn where it always is on the rectified canvas (board.outer_wall_px,
    open polyline). With strong light the camera does not see parts of it as blue, and the return
    lane was cut there. Empty mask if the setting is missing."""
    out = np.zeros(shape, np.uint8)
    pts = config["board"].get("outer_wall_px")
    if pts:
        cv2.polylines(out, [np.int32(pts)], False, 1, 3)
    return out > 0


def _clean_walls(mask: np.ndarray, band: int) -> np.ndarray:
    """Quita motas de color pequeñas y cierra cortes pequeños en las líneas de pared."""
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= band * band
    m = keep[lab].astype(np.uint8)
    k = max(3, (band // 2) | 1)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0


def _maze_box(red: np.ndarray, min_area_px: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) inclusivos del cuadrado del laberinto: rectángulo que envuelve todas las
    paredes rojas. Los huecos parten el marco rojo en trozos, por eso se usan todas las
    componentes y solo se descartan las motas de menos de min_area_px (ruido de color)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area_px]
    if not keep:
        raise RuntimeError("map_builder: no se detectan paredes rojas (hsv_ranges.wall_inner_red).")
    st = stats[keep]
    x0, y0 = st[:, cv2.CC_STAT_LEFT].min(), st[:, cv2.CC_STAT_TOP].min()
    x1 = (st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH]).max() - 1
    y1 = (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT]).max() - 1
    return int(x0), int(y0), int(x1), int(y1)


def _wall_band_px(config: dict) -> int:
    """Grosor de la pared del marco del laberinto en px (board.wall_thickness_mm)."""
    return max(1, int(round(float(config["board"]["wall_thickness_mm"]) * _px_per_mm(config))))


# ---------------------------------------------------------------------------------------------
# Límite exterior del RETORNO. Hay dos opciones; build_return_grid usa UNA (ver allí).
# ---------------------------------------------------------------------------------------------
def _envelope(walls: np.ndarray) -> np.ndarray:
    """OPCIÓN A · Envolvente convexa ("goma elástica") de todas las paredes rojas y azules: True dentro.
    Aguanta cortes en la línea azul, pero en las esquinas sin tablero deja dentro un triángulo de mesa."""
    out = np.zeros(walls.shape, np.uint8)
    pts = cv2.findNonZero(walls.astype(np.uint8))
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out > 0


def _enclosed(walls: np.ndarray) -> np.ndarray:
    """OPCIÓN B · Relleno: True en lo que está completamente ENCERRADO por las paredes (rojo + azul).
    Se rellena desde el borde de la imagen por todo lo que no es pared; lo que no se alcanza está
    dentro. Sigue la forma exacta del tablero, pero si la línea azul tiene un corte, el relleno
    entra por él y esa zona deja de contar como retorno."""
    passable = np.pad((~walls).astype(np.uint8), 1, constant_values=1)   # marco libre alrededor
    mask = np.zeros((passable.shape[0] + 2, passable.shape[1] + 2), np.uint8)
    cv2.floodFill(passable, mask, (0, 0), 2)                             # 2 = alcanzado desde fuera
    outside = passable[1:-1, 1:-1] == 2
    return ~outside


def _return_inflation_px(config: dict) -> int:
    """Engordado del carril de retorno: board.return_inflation_px si existe; si no, el mismo
    que el laberinto (board.wall_inflation_px)."""
    b = config["board"]
    return int(b.get("return_inflation_px", b["wall_inflation_px"]))


def _to_grid(obstacle: np.ndarray, config: dict) -> np.ndarray:
    """Máscara de obstáculos en px -> rejilla uint8 (píxel central de cada celda)."""
    cell = int(config["board"]["grid_cell_px"])
    H, W = obstacle.shape
    c0 = cell // 2
    return obstacle[c0:(H // cell) * cell:cell, c0:(W // cell) * cell:cell].astype(np.uint8)


# ---------------------------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------------------------
def build_occupancy_grid(
    warped_frame: np.ndarray,
    config: dict
) -> np.ndarray:
    """
    Returns:
        grid: 2D uint8 array of shape (132, 128) indexed as grid[row_y, col_x] with ONLY the
              maze square free (0 = free floor, 1 = pre-dilated obstacle or outside the maze).
    The goals are the doors of the maze frame (find_openings / door_selector), not a marker.
    """
    s = _segment(warped_frame, config)
    x0, y0, x1, y1 = _maze_box(s["red"], _wall_band_px(config) ** 2)
    inside = np.zeros_like(s["free"])
    inside[y0:y1 + 1, x0:x1 + 1] = True
    # La zona exterior se quita DESPUÉS de dilatar, para no engordar artificialmente los huecos
    grid = _to_grid(s["inflated"] | ~inside, config)
    return grid


def build_return_grid(warped_frame: np.ndarray, config: dict) -> np.ndarray:
    """Rejilla (132, 128) del camino de retorno: libre solo el carril exterior y los huecos del
    marco del laberinto (franja de wall_thickness_mm del borde del cuadrado rojo).
    Las paredes se engordan board.return_inflation_px (o wall_inflation_px si no está).
    Límite exterior (no el rectángulo de los ArUco): el retorno es solo lo que queda ENTRE el
    cuadrado rojo y la línea azul, y además tiene que ser suelo BLANCO o GRIS (saturación de hsv_ranges.floor_white, brillo >= board.return_floor_v_min). Opción activa: B (relleno). La A (envolvente) está comentada."""
    s = _segment(warped_frame, config, _return_inflation_px(config), board_region=False, require_white=True)
    x0, y0, x1, y1 = _maze_box(s["red"], _wall_band_px(config) ** 2)
    band = _wall_band_px(config)
    interior = np.zeros_like(s["free"])  # cuadrado del laberinto sin la franja del marco
    interior[y0 + band:y1 - band + 1, x0 + band:x1 - band + 1] = True
    # --- OPCIÓN A (envolvente convexa) · DESACTIVADA. Para volver a ella: descomentar la línea
    #     siguiente y comentar la de la OPCIÓN B.
    outside = ~_envelope(s["red"] | s["blue"])
    # --- OPCIÓN B (relleno: solo lo encerrado por la línea azul) · ACTIVA
    # outside = ~_enclosed(s["red"] | s["blue"])
    return _to_grid(s["inflated"] | interior | outside, config)


def _runs(v: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Tramos consecutivos True de longitud >= min_len, como (inicio, fin) inclusivos."""
    idx = np.flatnonzero(v)
    if len(idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[0, cut + 1], np.r_[cut, len(idx) - 1]
    return [(int(idx[a]), int(idx[e])) for a, e in zip(starts, ends) if idx[e] - idx[a] + 1 >= min_len]


def find_openings(warped_frame: np.ndarray, config: dict) -> list[tuple[int, int]]:
    """Huecos del marco del laberinto (entradas/salidas posibles), ordenados de arriba a abajo y
    de izquierda a derecha. Cada uno es el punto (x, y) en el centro del hueco, sobre la línea
    del marco rojo. Un hueco es un tramo del borde del cuadrado rojo en el que toda la franja del
    marco es suelo, con una anchura de al menos el diámetro de la canica (2 x ball_radius_px)."""
    s = _segment(warped_frame, config)
    free = s["free"]
    x0, y0, x1, y1 = _maze_box(s["red"], _wall_band_px(config) ** 2)
    band = _wall_band_px(config)
    min_len = 2 * int(config["board"]["ball_radius_px"])
    mid = band // 2
    out = []
    for a, c in _runs(free[y0:y0 + band, x0:x1 + 1].all(axis=0), min_len):            # arriba
        out.append((x0 + (a + c) // 2, y0 + mid))
    for a, c in _runs(free[y1 - band + 1:y1 + 1, x0:x1 + 1].all(axis=0), min_len):    # abajo
        out.append((x0 + (a + c) // 2, y1 - mid))
    for a, c in _runs(free[y0:y1 + 1, x0:x0 + band].all(axis=1), min_len):            # izquierda
        out.append((x0 + mid, y0 + (a + c) // 2))
    for a, c in _runs(free[y0:y1 + 1, x1 - band + 1:x1 + 1].all(axis=1), min_len):    # derecha
        out.append((x1 - mid, y0 + (a + c) // 2))
    return sorted(out, key=lambda p: (p[1], p[0]))
