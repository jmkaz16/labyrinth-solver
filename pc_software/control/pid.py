"""Decoupled X/Y PID tilt controller (docs/SPEC.md, section 6).

Two independent loops on the rectified canvas (pixels):
    X error -> roll   (+X, marble to the right  -> roll  > 0)
    Y error -> pitch  (+Y, marble down / front  -> pitch < 0)

Output is real board tilt in degrees, clamped to [-max_tilt_deg, +max_tilt_deg].
Gains and limits come only from config["control"] (settings.yaml):
    pid_x: {kp, ki, kd}   # outputs roll
    pid_y: {kp, ki, kd}   # outputs pitch
    max_tilt_deg

Design choices:
  - The D term uses the measured marble velocity from ball_tracker
    (derivative on measurement), so a new target never makes the output jump.
  - Anti-windup by conditional integration: the integral only grows while the
    output is not saturated, or when the error would pull it back from the limit.
"""

# Controller memory, shared between calls. reset_pid() puts it back to zero.
_state = {
    "integral_x": 0.0,
    "integral_y": 0.0,
}


def reset_pid() -> None:
    """Resets integral accumulators and derivative memory to 0.0 on game start/reset."""
    _state["integral_x"] = 0.0
    _state["integral_y"] = 0.0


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


def compute_tilt(
    current_pos_px: tuple[float, float],
    current_vel_px_s: tuple[float, float],
    target_px: tuple[int, int],
    dt: float,
    config: dict
) -> tuple[float, float]:
    """Returns (pitch, roll) in real tilt degrees (float) clamped within [-15.0, +15.0]."""
    control = config["control"]
    limit = float(control["max_tilt_deg"])

    error_x = float(target_px[0]) - float(current_pos_px[0])
    error_y = float(target_px[1]) - float(current_pos_px[1])
    vel_x, vel_y = float(current_vel_px_s[0]), float(current_vel_px_s[1])

    # +X -> roll > 0
    roll = _pid_axis(error_x, vel_x, control["pid_x"], "integral_x", dt, limit)
    # +Y -> pitch < 0: same loop on Y, sign flipped at the output
    pitch = -_pid_axis(error_y, vel_y, control["pid_y"], "integral_y", dt, limit)

    return pitch, roll
