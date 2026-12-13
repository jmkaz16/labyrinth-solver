"""LQR path tracking (control.mode: lqr).

Per axis, with the marble as a double integrator (a = g * tilt) and the error to a reference that
moves along the path:

    x = [position - path point next to the marble, velocity - path speed]
    tilt = -K x - disturbance

K minimises  sum( x' Q x + R tilt^2 ): Q and R say how much 1 px of deviation, 1 px/s of speed error
and 1 deg of tilt cost (control.lqr). K comes from the discrete Riccati equation; it is FIXED for
a given model and weights, it does not adapt while running. What changes along the path is the
reference speed. The estimator (control.estimator) compensates the delay and the disturbance.
"""

from functools import lru_cache

import numpy as np

DEFAULTS = {
    "pos_tol_px": 12.0,        # deviation that "costs" as much as max_effort_deg
    "vel_tol_px_s": 60.0,      # speed error that costs the same
    "effort_deg": 1.5,
}


def settings(control: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(control.get("lqr", {}) or {})
    return out


@lru_cache(maxsize=8)
def gain(g: float, dt: float, pos_tol: float, vel_tol: float, effort: float) -> tuple[float, float]:
    """(deg per px, deg per px/s) from the discrete algebraic Riccati equation."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * g * dt * dt], [g * dt]])
    Q = np.diag([pos_tol ** -2.0, vel_tol ** -2.0])
    R = np.array([[effort ** -2.0]])
    P = Q.copy()
    K = np.zeros((1, 2))
    for _ in range(5000):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        new = Q + A.T @ P @ (A - B @ K)
        done = np.allclose(new, P, rtol=1e-9, atol=1e-15)
        P = new
        if done:
            break
    return float(K[0, 0]), float(K[0, 1])


def track(pos, vel, ref_pos, ref_vel, g: float, control: dict) -> tuple[float, float]:
    """Tilt (deg) toward (+x, +y)."""
    q = settings(control)
    kp, kv = gain(float(g), 1.0 / float(control.get("loop_hz", 30)), float(q["pos_tol_px"]),
                  float(q["vel_tol_px_s"]), float(q["effort_deg"]))
    return tuple(kp * (ref_pos[k] - pos[k]) + kv * (ref_vel[k] - vel[k]) for k in (0, 1))
