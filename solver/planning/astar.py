"""
planning/astar.py  ·  Planificación de trayectoria A* (SPEC §6)

    plan_path(grid, start_px, goal_px, waypoints_px=None)                    -> list[(x, y)]
    plan_route(grid, openings, start_letter, end_letter)                     -> list[(x, y)]
    get_next_target(path_px, current_pos_px, lookahead_px, replan_threshold_px) -> ((xt, yt), needs_replan)

- grid: uint8 (132, 128) de map_builder, grid[fila_y, col_x], 0 = libre, 1 = obstáculo ya dilatado.
- Todas las posiciones de entrada y salida van en píxeles (x, y) del lienzo rectificado 640x661.
- A* 8-conexo con heurística octil y sin cortar esquinas en diagonal.
- Pasa en orden por waypoints_px antes de ir a goal_px.
- Recuperación BFS: si la canica (o un waypoint / la meta) cae en una celda dilatada por inercia,
  se parte de la celda libre más cercana.
- get_next_target marca needs_replan cuando la desviación supera replan_threshold_px.

Motor: librería python-astar (`pip install astar`). Si no está instalada se usa una
implementación interna con la misma interfaz.
"""
from __future__ import annotations

import heapq
import math
from collections import deque

import cv2
import numpy as np

from utils import load_config

try:
    from astar import find_path as _lib_find_path
    BACKEND = "python-astar"
except ImportError:  # pragma: no cover
    _lib_find_path = None
    BACKEND = "interno"

# plan_path no recibe config (firma del SPEC), así que el tamaño de celda se lee de settings.yaml.
CELL_PX = int(load_config()["board"]["grid_cell_px"])
_SQRT2 = math.sqrt(2.0)
CLEARANCE_WEIGHT = 3.0      # cost of a step touching an obstacle, see _clearance_cost
_NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------------------------
# Conversión píxel <-> celda
# ---------------------------------------------------------------------------------------------
def px_to_cell(p_px) -> tuple[int, int]:
    """(x, y) en px -> (fila, col)."""
    x, y = p_px
    return int(y // CELL_PX), int(x // CELL_PX)


def cell_to_px(rc) -> tuple[int, int]:
    """(fila, col) -> centro de la celda (x, y) en px."""
    r, c = rc
    return int(c * CELL_PX + CELL_PX // 2), int(r * CELL_PX + CELL_PX // 2)


def nearest_free_cell(grid: np.ndarray, rc) -> tuple[int, int] | None:
    """Recuperación BFS: celda libre más cercana a rc expandiendo en 8-vecindad.

    Si la canica está en una celda dilatada, como mucho está a wall_inflation_px de su pasillo,
    mientras que el pasillo del otro lado queda al menos a pared + inflado; por eso la primera
    celda libre que encuentra el BFS es la de su propio pasillo.
    """
    H, W = grid.shape
    start = (min(max(int(rc[0]), 0), H - 1), min(max(int(rc[1]), 0), W - 1))
    if grid[start] == 0:
        return start
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in _NEIGHBORS_8:
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < H and 0 <= nb[1] < W and nb not in seen:
                if grid[nb] == 0:
                    return nb
                seen.add(nb)
                q.append(nb)
    return None


# ---------------------------------------------------------------------------------------------
# Núcleo A*
# ---------------------------------------------------------------------------------------------
def _find_path_interno(start, goal, neighbors_fnct, heuristic_cost_estimate_fnct, distance_between_fnct):
    """A* de respaldo con la misma interfaz que astar.find_path."""
    if start == goal:
        return [start]
    g = {start: 0.0}
    parent = {start: None}
    open_q = [(heuristic_cost_estimate_fnct(start, goal), 0, start)]
    closed = set()
    tie = 0
    while open_q:
        _, _, cur = heapq.heappop(open_q)
        if cur in closed:
            continue
        if cur == goal:
            out = []
            while cur is not None:
                out.append(cur)
                cur = parent[cur]
            return out[::-1]
        closed.add(cur)
        for nb in neighbors_fnct(cur):
            if nb in closed:
                continue
            ng = g[cur] + distance_between_fnct(cur, nb)
            if ng < g.get(nb, math.inf):
                g[nb] = ng
                parent[nb] = cur
                tie += 1
                heapq.heappush(open_q, (ng + heuristic_cost_estimate_fnct(nb, goal), tie, nb))
    return None


def _clearance_cost(grid: np.ndarray, clearance_px: float) -> np.ndarray | None:
    """Extra cost (0..1) of the cells closer than clearance_px to an obstacle: keeps the path in
    the middle of the corridors, away from the wall ends where the marble gets caught."""
    if clearance_px <= 0:
        return None
    free = np.pad((grid == 0).astype(np.uint8), 1)
    d = cv2.distanceTransform(free, cv2.DIST_L2, 5)[1:-1, 1:-1] * CELL_PX
    return np.clip(1.0 - d / float(clearance_px), 0.0, 1.0)


def _plan_cells(grid: np.ndarray, start_rc, goal_rc, clearance_px: float = 0.0) -> list[tuple[int, int]]:
    H, W = grid.shape
    free = grid == 0
    near_wall = _clearance_cost(grid, clearance_px)

    def neighbors(n):
        r, c = n
        for dr, dc in _NEIGHBORS_8:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < H and 0 <= cc < W) or not free[rr, cc]:
                continue
            if dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                continue  # sin cortar esquinas
            yield rr, cc

    def distance_between(a, b):
        step = _SQRT2 if (a[0] != b[0] and a[1] != b[1]) else 1.0
        return step if near_wall is None else step * (1.0 + CLEARANCE_WEIGHT * float(near_wall[b]))

    def heuristic(a, b):  # distancia octil (admisible en 8-vecindad)
        dy, dx = abs(a[0] - b[0]), abs(a[1] - b[1])
        return max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)

    finder = _lib_find_path if _lib_find_path is not None else _find_path_interno
    path = finder(start_rc, goal_rc, neighbors_fnct=neighbors,
                  heuristic_cost_estimate_fnct=heuristic, distance_between_fnct=distance_between)
    return list(path) if path is not None else []


# ---------------------------------------------------------------------------------------------
# API del contrato
# ---------------------------------------------------------------------------------------------
def plan_path(
    grid: np.ndarray,
    start_px: tuple[float, float],
    goal_px: tuple[int, int],
    waypoints_px: list[tuple[int, int]] | None = None,
    clearance_px: float = 0.0
) -> list[tuple[int, int]]:
    """Returns ordered list of cell-center waypoints [(x0, y0), ...] in pixels, or [] if no path exists."""
    cells = []
    for p in [start_px, *(waypoints_px or []), goal_px]:
        rc = nearest_free_cell(grid, px_to_cell(p))
        if rc is None:
            return []
        cells.append(rc)

    full: list[tuple[int, int]] = []
    for a, b in zip(cells[:-1], cells[1:]):
        seg = _plan_cells(grid, a, b, clearance_px)
        if not seg:
            return []
        full.extend(seg if not full else seg[1:])  # sin repetir el punto de unión
    return [cell_to_px(rc) for rc in full]


# ---------------------------------------------------------------------------------------------
# Rutas entre huecos por LETRA (las letras las envía el módulo de la mano)
# ---------------------------------------------------------------------------------------------
def opening_letters(openings: list[tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """{'A': (x, y), 'B': ...}: letra de cada hueco en el orden de map_builder.find_openings
    (de arriba a abajo y, a igual altura, de izquierda a derecha)."""
    return {chr(ord("A") + i): (int(p[0]), int(p[1])) for i, p in enumerate(openings)}


def plan_route(
    grid: np.ndarray,
    openings: list[tuple[int, int]],
    start_letter: str,
    end_letter: str,
    waypoints_px: list[tuple[int, int]] | None = None,
    clearance_px: float = 0.0
) -> list[tuple[int, int]]:
    """Ruta en px desde el hueco start_letter hasta el hueco end_letter (p. ej. "A" -> "D").

    grid:     map_builder.build_occupancy_grid -> ruta por el LABERINTO
              map_builder.build_return_grid    -> ruta por el camino de RETORNO
    openings: map_builder.find_openings (los huecos que nombran las letras)
    Devuelve [] si no hay camino; ValueError si una letra no existe o son iguales.
    """
    letters = opening_letters(openings)
    start, end = str(start_letter).strip().upper(), str(end_letter).strip().upper()
    for name in (start, end):
        if name not in letters:
            raise ValueError(f"astar: el hueco '{name}' no existe. Huecos: {', '.join(letters) or 'ninguno'}")
    if start == end:
        raise ValueError(f"astar: inicio y fin son el mismo hueco ('{start}')")
    return plan_path(grid, letters[start], letters[end], waypoints_px, clearance_px)


# Estado interno del seguidor: índice de avance sobre la ruta actual. Evita que el punto más
# cercano "salte" a un tramo de la ruta que pasa al otro lado de una pared.
_follower = {"path": None, "idx": 0, "s": 0.0}


def get_next_target(
    path_px: list[tuple[int, int]],
    current_pos_px: tuple[float, float],
    lookahead_px: float = 35.0,
    replan_threshold_px: float = 25.0
) -> tuple[tuple[float, float], bool]:
    """Returns (target_px, needs_replan) where needs_replan is True if deviation > replan_threshold_px.

    OBJETIVO CONTINUO: la canica se proyecta sobre la ruta (sobre los tramos entre waypoints, no
    sobre el waypoint más cercano) y el objetivo se coloca EXACTAMENTE lookahead_px más adelante a
    lo largo de la ruta, interpolando entre waypoints. Así el objetivo se desliza suave en vez de
    saltar de casilla en casilla (5-7 px). target_px lleva decimales (px con una cifra decimal).
    """
    if not path_px:
        return (float(current_pos_px[0]), float(current_pos_px[1])), True

    if _follower["path"] is not path_px:  # ruta nueva (plan_path o replanificación)
        _follower["path"] = path_px
        _follower["idx"] = 0

    P = np.asarray(path_px, dtype=float)
    pos = np.asarray(current_pos_px, dtype=float)
    if len(P) == 1:                       # ruta de un solo punto: el objetivo es ese punto
        deviation = float(np.hypot(*(P[0] - pos)))
        return (float(P[0, 0]), float(P[0, 1])), deviation > replan_threshold_px

    seg = np.diff(P, axis=0)                          # tramos entre waypoints consecutivos
    seg_len = np.hypot(*seg.T)
    s = np.r_[0.0, np.cumsum(seg_len)]                # longitud de arco acumulada en cada waypoint

    # Tramos candidatos: solo en una ventana (en longitud de arco) alrededor del avance, para no
    # "saltar" a un tramo de la ruta que pase al otro lado de una pared.
    i = _follower["idx"]
    cand = np.flatnonzero((s[:-1] >= s[i] - replan_threshold_px) &
                          (s[:-1] <= s[i] + 2.0 * (lookahead_px + replan_threshold_px)))
    if len(cand) == 0:
        cand = np.array([min(i, len(seg) - 1)])

    # Proyección de la canica sobre cada tramo candidato -> punto de la ruta más cercano
    t = ((pos - P[cand]) * seg[cand]).sum(axis=1) / np.maximum(seg_len[cand] ** 2, 1e-9)
    t = np.clip(t, 0.0, 1.0)
    proj = P[cand] + seg[cand] * t[:, None]
    d = np.hypot(*(proj - pos).T)
    m = int(d.argmin())
    k = int(cand[m])                                  # tramo donde está la canica
    deviation = float(d[m])
    _follower["idx"] = max(i, k)                      # el avance nunca retrocede
    _follower["s"] = float(s[k] + t[m] * seg_len[k])  # longitud de arco de la canica (path_reference)

    # Objetivo: lookahead_px por delante a lo largo de la ruta (o el final de la ruta)
    s_target = min(s[k] + t[m] * seg_len[k] + lookahead_px, s[-1])
    j = min(int(np.searchsorted(s, s_target, side="right")) - 1, len(seg) - 1)
    f = (s_target - s[j]) / max(seg_len[j], 1e-9)
    xt, yt = P[j] + f * seg[j]
    return (round(float(xt), 1), round(float(yt), 1)), deviation > replan_threshold_px


# ---------------------------------------------------------------------------------------------
# Path reference: where the marble should go and HOW FAST
# ---------------------------------------------------------------------------------------------
SPEED_DEFAULTS = {
    "cruise_speed_px_s": 130.0,     # straights
    "corner_speed_px_s": 70.0,      # 90 deg turns (gentler turns in between)
    "goal_speed_px_s": 60.0,        # at the goal door
    "brake_px_s2": 200.0,           # planned deceleration before a corner or the goal
    "corner_window_px": 30.0,       # path length on each side used to measure a turn
}
_profile = {"path": None, "key": None}


def _speed_profile(path_px, sp: dict):
    """(points, arc length, allowed speed at each point). Computed once per path."""
    key = tuple(sp.values())
    if _profile["path"] is path_px and _profile["key"] == key:
        return _profile["data"]
    P = np.asarray(path_px, dtype=float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    at = lambda q: np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]  # noqa: E731
    w = float(sp["corner_window_px"])
    before, after = P - at(s - w), at(s + w) - P
    norm = np.maximum(np.hypot(*before.T) * np.hypot(*after.T), 1e-9)
    cos = np.clip((before * after).sum(axis=1) / norm, -1.0, 1.0)
    cos[(s < 1.0) | (s > s[-1] - 1.0)] = 1.0                 # no turn at the ends
    turn = np.clip(np.degrees(np.arccos(cos)) / 90.0, 0.0, 1.0)
    cruise, corner = float(sp["cruise_speed_px_s"]), float(sp["corner_speed_px_s"])
    v = cruise + (min(corner, cruise) - cruise) * turn
    v[-1] = min(v[-1], float(sp["goal_speed_px_s"]))
    for i in range(len(v) - 2, -1, -1):                      # brake in time for what comes next
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * float(sp["brake_px_s2"]) * (s[i + 1] - s[i])))
    _profile.update(path=path_px, key=key, data=(P, s, v))
    return _profile["data"]


def path_reference(path_px, current_pos_px, config: dict) -> tuple[dict, bool]:
    """get_next_target plus the speed: the marble runs along the straights and only slows down
    before corners and the goal. The waypoints are never stops.

    Returns ({"target": lookahead point, "point": path point next to the marble,
              "direction": unit vector along the path, "speed": px/s}, needs_replan)."""
    pl = config["planning"]
    look = float(pl["lookahead_px"])
    target, needs_replan = get_next_target(path_px, current_pos_px, look, float(pl["replan_threshold_px"]))
    pos = np.asarray(current_pos_px, dtype=float)
    if len(path_px) < 2:
        return {"target": target, "point": target, "direction": (0.0, 0.0), "speed": 0.0}, needs_replan
    sp = dict(SPEED_DEFAULTS)
    sp.update({k: pl[k] for k in SPEED_DEFAULTS if k in pl})
    P, s, v = _speed_profile(path_px, sp)
    s_pos = _follower["s"]
    point = (float(np.interp(s_pos, s, P[:, 0])), float(np.interp(s_pos, s, P[:, 1])))
    ahead = min(s_pos + look, s[-1])
    q = np.array([np.interp(ahead, s, P[:, 0]), np.interp(ahead, s, P[:, 1])])
    speed = float(np.interp(s_pos, s, v))
    at_end = ahead - s_pos <= 5.0
    d = np.asarray(path_px[-1], dtype=float) - pos if at_end else q - point
    n = float(np.hypot(*d))
    if at_end:                        # around the goal: no full speed back and forth across it
        speed = min(speed, 1.5 * n)
    return {"target": target, "point": point, "direction": (d[0] / n, d[1] / n) if n > 1e-6 else (0.0, 0.0),
            "speed": speed}, needs_replan
