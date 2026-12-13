"""Tilt controller: marble position/velocity on the canvas -> board tilt (pitch, roll) in degrees.

control.mode selects the law:

  "velocity" (default in settings.yaml): the target is a RANGE, not a point.
      The marble is asked to move toward the target at a gentle speed:
          v_des = direction to target * min(cruise_speed_px_s, approach_gain * (d - target_radius_px))
          v_des = 0 once it is within target_radius_px
          tilt  = kv * (v_des - v)                  (per axis, + breakaway, see below)
      Far from the target it rolls at cruise speed instead of accelerating at full tilt; near it
      it slows down; inside the radius it is only braked. Breakaway: a stopped marble does not
      roll with a small tilt (static friction), so while it is stopped outside the radius an
      extra tilt toward the target grows at breakaway_rate_deg_s, and is dropped as soon as it
      rolls (rolling friction is much lower than static friction). No friction value has to be known.
      Keys: cruise_speed_px_s, approach_gain, target_radius_px, kv, breakaway_rate_deg_s,
            stuck_speed_px_s.

  "position" (legacy): decoupled X/Y PID on the position error, described below.

Two independent loops on the rectified canvas (pixels):
    X error -> roll   (+X, marble to the right  -> roll  > 0)
    Y error -> pitch  (+Y, marble down / front  -> pitch < 0)

Output is real board tilt in degrees, clamped to [-max_tilt_deg, +max_tilt_deg].
Gains and limits come only from config["control"] (settings.yaml):
    pid_x: {kp, ki, kd}   # outputs roll
    pid_y: {kp, ki, kd}   # outputs pitch
    max_tilt_deg
    output_tau_s          # optional: low-pass time constant of the output (0 = off)
    max_rate_deg_s        # optional: max change of the output per second (0 = off)
    fast_release          # optional: smoothing only when the tilt grows; reducing or
                          #   reversing it is immediate (stops a marble that broke free)
    min_tilt_deg          # optional: static friction kick (0 = off), see _kick
    stuck_speed_px_s      #   the marble counts as stopped below this speed (default 15)
    deadband_px           #   no kick closer than this to the target (default 10)

Design choices:
  - The D term uses the measured marble velocity from ball_tracker
    (derivative on measurement), so a new target never makes the output jump.
  - Anti-windup by conditional integration: the integral only grows while the
    output is not saturated, or when the error would pull it back from the limit.
  - Smooth output (smooth_output): the PID output goes through a first-order
    low-pass filter (output_tau_s) and a slew-rate limiter (max_rate_deg_s), so
    the platform tilt changes little by little and never jumps.
    reset_pid() does NOT reset it (a new leg must start from the current tilt);
    reset_output() does, and must be called whenever the platform is levelled
    by other means (<0,0>).
"""

import math

from . import estimator, lqr

PUSH_AVERAGE_S = 0.3      # path following: the velocity is averaged over this time to know if it is stuck
PUSH_RELEASE_S = 0.05     # ... and once it leaves, the push disappears this fast

# Controller memory, shared between calls. reset_pid() puts it back to zero.
_state = {
    "integral_x": 0.0,
    "integral_y": 0.0,
    "mean_vel": [0.0, 0.0],   # path following: velocity averaged over PUSH_AVERAGE_S
    "breakaway": 0.0,     # velocity mode: extra tilt (deg) toward the target while stuck
}

# Last tilt sent (deg), memory of smooth_output(). reset_output() puts it back to zero.
_output = {"pitch": 0.0, "roll": 0.0}


def reset_pid() -> None:
    """Resets integral accumulators and derivative memory to 0.0 on game start/reset."""
    _state["integral_x"] = 0.0
    _state["integral_y"] = 0.0
    _state["breakaway"] = 0.0
    _state["mean_vel"] = [0.0, 0.0]


def reset_output(pitch: float = 0.0, roll: float = 0.0) -> None:
    """Tells smooth_output where the platform is now (default: level)."""
    _output["pitch"] = float(pitch)
    _output["roll"] = float(roll)
    estimator.reset()


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _pid_axis(error: float, velocity: float, gains: dict, key: str,
              dt: float, limit: float) -> float:
    """One PID loop. Returns the clamped output; updates the integral in _state."""
    kp, ki, kd = float(gains["kp"]), float(gains["ki"]), float(gains["kd"])

    # The marble moving toward +axis reduces the error, so the D term subtracts velocity.
    p_d = kp * error - kd * velocity
    integral = _state[key]

    if dt > 0.0:
        candidate = integral + error * dt
        unclamped = p_d + ki * candidate
        saturated = abs(unclamped) > limit
        pulls_back = (unclamped > 0) != (error > 0)
        if not saturated or pulls_back:
            integral = candidate
            _state[key] = integral

    return _clamp(p_d + ki * integral, limit)


def _kick(out: float, error: float, velocity: float, control: dict) -> float:
    """Static friction: a stopped marble does not roll with a tiny tilt, so if it is stopped and
    still away from the target, the axis gets at least min_tilt_deg toward the target."""
    min_tilt = float(control.get("min_tilt_deg", 0.0) or 0.0)
    if min_tilt <= 0.0 or abs(error) <= float(control.get("deadband_px", 10.0)):
        return out
    if abs(velocity) >= float(control.get("stuck_speed_px_s", 15.0)) or abs(out) >= min_tilt:
        return out
    return min_tilt if error > 0 else -min_tilt


def compute_tilt(
    current_pos_px: tuple[float, float],
    current_vel_px_s: tuple[float, float],
    target_px: tuple[int, int],
    dt: float,
    config: dict,
    ref: dict | None = None
) -> tuple[float, float]:
    """Returns (pitch, roll) in real tilt degrees (float), clamped to [-max_tilt_deg, +max_tilt_deg]
    and smoothed by smooth_output(). `ref` = planning.astar.path_reference(): with it the marble
    follows the path at the speed of each stretch (see _path_tilt) instead of stopping at target_px."""
    control = config["control"]
    limit = float(control["max_tilt_deg"])
    if ref is not None and control.get("mode", "position") in ("velocity", "lqr"):
        pitch, roll = _path_tilt(current_pos_px, current_vel_px_s, ref, dt, config, limit)
        return smooth_output(pitch, roll, dt, config)
    if control.get("mode", "position") in ("velocity", "lqr"):
        pitch, roll = _velocity_tilt(current_pos_px, current_vel_px_s, target_px, dt, control, limit)
        return smooth_output(pitch, roll, dt, config)

    error_x = float(target_px[0]) - float(current_pos_px[0])
    error_y = float(target_px[1]) - float(current_pos_px[1])
    vel_x, vel_y = float(current_vel_px_s[0]), float(current_vel_px_s[1])

    # +X -> roll > 0
    roll = _kick(_pid_axis(error_x, vel_x, control["pid_x"], "integral_x", dt, limit),
                 error_x, vel_x, control)
    # +Y -> pitch < 0: same loop on Y, sign flipped at the output
    pitch = -_kick(_pid_axis(error_y, vel_y, control["pid_y"], "integral_y", dt, limit),
                   error_y, vel_y, control)

    return smooth_output(pitch, roll, dt, config)


def desired_velocity(pos, target, control: dict) -> tuple[float, float]:
    """Velocity (px/s) the marble is asked to have: toward the target, slower when close,
    zero inside target_radius_px."""
    ex, ey = float(target[0]) - float(pos[0]), float(target[1]) - float(pos[1])
    d = math.hypot(ex, ey)
    radius = float(control.get("target_radius_px", 20.0))
    if d <= radius:
        return 0.0, 0.0
    speed = min(float(control.get("cruise_speed_px_s", 80.0)),
                float(control.get("approach_gain", 2.0)) * (d - radius))
    return ex / d * speed, ey / d * speed


def _velocity_tilt(pos, vel, target, dt: float, control: dict, limit: float) -> tuple[float, float]:
    """Velocity mode (see the module docstring). Returns (pitch, roll), clamped."""
    vdx, vdy = desired_velocity(pos, target, control)
    vx, vy = float(vel[0]), float(vel[1])
    kv = float(control.get("kv", 0.006))
    tx = kv * (vdx - vx)              # tilt toward +X (roll)
    ty = kv * (vdy - vy)              # tilt toward +Y (-pitch)

    ex, ey = float(target[0]) - float(pos[0]), float(target[1]) - float(pos[1])
    d = math.hypot(ex, ey)
    outside = d > float(control.get("target_radius_px", 20.0))
    stuck = math.hypot(vx, vy) < float(control.get("stuck_speed_px_s", 15.0))
    rate = float(control.get("breakaway_rate_deg_s", 0.0) or 0.0)
    b = _state["breakaway"]
    if rate > 0.0 and outside and stuck:
        b = min(limit, b + rate * max(0.0, dt))
    else:
        b = 0.0          # it rolls: static friction is gone, the extra tilt must go at once
    _state["breakaway"] = b
    if b > 0.0 and d > 0.0:
        tx += b * ex / d
        ty += b * ey / d

    return -_clamp(ty, limit), _clamp(tx, limit)


def _path_tilt(pos, vel, ref: dict, dt: float, config: dict, limit: float) -> tuple[float, float]:
    """Path following, modes "velocity" (PI on the speed) and "lqr". Returns (pitch, roll).

    Both use the delay-compensated state of control.estimator, the speed of path_reference() and the
    breakaway tilt of a stopped marble; only the feedback law is different."""
    control = config["control"]
    p, v, disturbance = estimator.update(pos, vel, dt, config)
    model = estimator.settings(control)
    ex, ey = ref["target"][0] - p[0], ref["target"][1] - p[1]
    d = math.hypot(ex, ey) or 1.0
    aim = (ex / d, ey / d)

    if control.get("mode") == "lqr":
        vd = (ref["direction"][0] * ref["speed"], ref["direction"][1] * ref["speed"])
        u = lqr.track(p, v, ref["point"], vd, model["accel_px_s2_per_deg"], control)
    else:
        vd = (aim[0] * ref["speed"], aim[1] * ref["speed"])
        kv = float(control.get("kv", 0.01))
        u = (kv * (vd[0] - v[0]), kv * (vd[1] - v[1]))
    comp = float(control.get("disturbance_gain", 1.0))
    # A rolling marble never needs the full tilt. With the delay, 5 deg add 300 px/s before the
    # image shows anything: that fed a full-tilt oscillation between two walls.
    rolling = min(limit, float(control.get("rolling_max_tilt_deg", limit)))
    u = [_clamp(u[k] - comp * disturbance[k], rolling) for k in (0, 1)]

    # Push: while the marble goes nowhere (static friction, 1 to 3 deg depending on the place, a dip
    # of the floor, a wall end) an extra tilt toward the target grows, and it is dropped as soon as
    # the marble leaves. The velocity is averaged: a marble shaking in a corner is fast but stays.
    dt = max(0.0, float(dt))
    mean = _state["mean_vel"]
    for k in (0, 1):
        mean[k] += (float(vel[k]) - mean[k]) * dt / (PUSH_AVERAGE_S + dt)
    b = _state["breakaway"]
    if math.hypot(*mean) < float(control.get("stuck_speed_px_s", 15.0)):
        b = min(limit, b + float(control.get("breakaway_rate_deg_s", 3.0)) * dt)
    else:
        b -= b * min(1.0, dt / PUSH_RELEASE_S)
    _state["breakaway"] = b
    u = [u[k] + b * aim[k] for k in (0, 1)]
    return -_clamp(u[1], limit), _clamp(u[0], limit)


def smooth_output(pitch: float, roll: float, dt: float, config: dict) -> tuple[float, float]:
    """Moves the last tilt sent toward (pitch, roll): low-pass (output_tau_s), then at most
    max_rate_deg_s * dt per call, clamped to max_tilt_deg. Also used to level the platform
    slowly: smooth_output(0, 0, dt, config). With both settings at 0 it returns the input."""
    control = config["control"]
    limit = float(control["max_tilt_deg"])
    tau = float(control.get("output_tau_s", 0.0) or 0.0)
    rate = float(control.get("max_rate_deg_s", 0.0) or 0.0)
    dt = max(0.0, float(dt))
    out = []
    fast_release = bool(control.get("fast_release", False))
    for key, target in (("pitch", float(pitch)), ("roll", float(roll))):
        prev = _output[key]
        value = target
        if fast_release and prev * target <= 0.0:
            prev = 0.0                # the tilt is dropped (or reversed) at once ...
        if fast_release and abs(target) <= abs(prev):
            value = _clamp(target, limit)   # ... only tilting MORE is smoothed
            _output[key] = value
            out.append(value)
            continue
        if tau > 0.0:
            value = prev + (target - prev) * (dt / (tau + dt))
        if rate > 0.0:
            value = prev + _clamp(value - prev, rate * dt)
        value = _clamp(value, limit)
        _output[key] = value
        out.append(value)
    estimator.record(out[0], out[1])
    return out[0], out[1]
