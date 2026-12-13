"""Marble state estimator: where the marble is NOW, not where the camera saw it.

A tilt command takes about control.estimator.delay_s (0.17 s measured: camera + serial + servos) to
show in the image. Without compensating it, any gain high enough to be useful oscillates. Per axis:

    acceleration = accel_px_s2_per_deg * tilt(t - delay) + d

    1. A fixed-gain observer (bandwidth_rad_s) follows the measured position and estimates the
       velocity and d, the slowly changing disturbance (board not level, uneven floor, friction).
    2. The state is moved forward by delay_s with the tilts already sent.

    update(pos, vel, dt, config) -> (pos_now, vel_now, disturbance_deg)     call once per frame
    record(pitch, roll)                                                     after every command
    reset()                                                                 board levelled / new game

A stopped marble is held by static friction, which the model does not have: there is no prediction.
d is kept, it remembers the slope of the floor there (control.pid adds the breakaway tilt).
Axes: x <- roll, y <- -pitch (same signs as control.pid).
"""

import math
from collections import deque

DEFAULTS = {
    "accel_px_s2_per_deg": 330.0,   # measured on both axes; 5/7 g for a rolling ball gives 329
    "delay_s": 0.17,                # tilt command -> seen in the image
    "bandwidth_rad_s": 6.0,         # higher: faster but noisier
    "max_disturbance_deg": 1.5,
}

_state: dict = {}


def settings(control: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(control.get("estimator", {}) or {})
    return out


def reset() -> None:
    """Forgets the marble and the tilts sent (the platform is flat)."""
    _state.update(clock=0.0, p=None, v=[0.0, 0.0], d=[0.0, 0.0], sent=deque([(-1e9, 0.0, 0.0)]))


reset()


def record(pitch: float, roll: float) -> None:
    """Stores the tilt just sent, as (tilt toward +x, tilt toward +y)."""
    _state["sent"].append((_state["clock"], float(roll), -float(pitch)))


def lost(dt: float) -> None:
    """One frame without the marble: time goes on, the next position starts a new estimate."""
    _state["clock"] += max(0.0, float(dt))
    _state["p"] = None


def _tilts_between(t0: float, t1: float) -> list[tuple[float, float, float]]:
    """Tilts in force between t0 and t1: [(duration, ux, uy), ...]."""
    sent, out = _state["sent"], []
    for i, (t, ux, uy) in enumerate(sent):
        end = sent[i + 1][0] if i + 1 < len(sent) else t1
        a, b = max(t, t0), min(end, t1)
        if b > a:
            out.append((b - a, ux, uy))
    return out


def update(pos, vel, dt: float, config: dict):
    control = config["control"]
    es = settings(control)
    g, delay = float(es["accel_px_s2_per_deg"]), float(es["delay_s"])
    s = _state
    dt = max(0.0, float(dt))
    s["clock"] += dt
    now = s["clock"]
    while len(s["sent"]) > 2 and s["sent"][1][0] < now - delay - 0.5:
        s["sent"].popleft()

    if s["p"] is None or math.hypot(pos[0] - s["p"][0], pos[1] - s["p"][1]) > 80.0 or dt > 0.3:
        s["p"], s["v"], s["d"] = [float(pos[0]), float(pos[1])], [float(vel[0]), float(vel[1])], [0.0, 0.0]
    elif dt > 0.0:
        th = math.exp(-float(es["bandwidth_rad_s"]) * dt)       # critically damped observer
        kp, kv, kd = 1 - th ** 3, 1.5 * (1 - th * th) * (1 - th), (1 - th) ** 3
        lim = float(es["max_disturbance_deg"]) * g
        past = _tilts_between(now - delay - dt, now - delay)
        for k in (0, 1):
            a = g * sum(x[0] * x[1 + k] for x in past) / dt + s["d"][k]
            p = s["p"][k] + s["v"][k] * dt + 0.5 * a * dt * dt
            r = float(pos[k]) - p
            s["p"][k] = p + kp * r
            s["v"][k] += a * dt + kv * r / dt
            s["d"][k] = max(-lim, min(lim, s["d"][k] + kd * r / (dt * dt)))

    stuck = float(control.get("stuck_speed_px_s", 15.0))
    if math.hypot(vel[0], vel[1]) < stuck and math.hypot(*s["v"]) < 2.0 * stuck:
        return tuple(s["p"]), (0.0, 0.0), (s["d"][0] / g, s["d"][1] / g)

    p, v = list(s["p"]), list(s["v"])
    for h, *u in _tilts_between(now - delay, now):
        for k in (0, 1):
            a = g * u[k] + s["d"][k]
            p[k] += v[k] * h + 0.5 * a * h * h
            v[k] += a * h
    return tuple(p), tuple(v), (s["d"][0] / g, s["d"][1] / g)
