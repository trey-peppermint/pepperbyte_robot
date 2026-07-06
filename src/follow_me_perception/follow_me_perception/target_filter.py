"""Pure helpers for stabilizing follow-me target estimates."""

from typing import Tuple

import math


def compute_ema_alpha(dt: float, tau_s: float) -> float:
    """Return an EMA blend factor from dt and time constant."""
    if tau_s <= 0.0:
        return 1.0
    if dt <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dt / (tau_s + dt)))


def blend_xy(prev_xy: Tuple[float, float], meas_xy: Tuple[float, float], alpha: float) -> Tuple[float, float]:
    alpha = max(0.0, min(1.0, alpha))
    return (
        (1.0 - alpha) * prev_xy[0] + alpha * meas_xy[0],
        (1.0 - alpha) * prev_xy[1] + alpha * meas_xy[1],
    )


def measurement_jump(prev_xy: Tuple[float, float], meas_xy: Tuple[float, float]) -> float:
    return math.hypot(meas_xy[0] - prev_xy[0], meas_xy[1] - prev_xy[1])


def measurement_speed(prev_xy: Tuple[float, float], meas_xy: Tuple[float, float], dt: float) -> float:
    if dt <= 1e-6:
        return math.inf
    return measurement_jump(prev_xy, meas_xy) / dt


def should_reject_measurement(
    prev_xy: Tuple[float, float],
    meas_xy: Tuple[float, float],
    dt: float,
    max_jump_m: float,
    max_speed_mps: float,
) -> bool:
    if max_jump_m > 0.0 and measurement_jump(prev_xy, meas_xy) > max_jump_m:
        return True
    if max_speed_mps > 0.0 and measurement_speed(prev_xy, meas_xy, dt) > max_speed_mps:
        return True
    return False


def blend_velocity(
    prev_vel_xy: Tuple[float, float], raw_vel_xy: Tuple[float, float], alpha: float
) -> Tuple[float, float]:
    return blend_xy(prev_vel_xy, raw_vel_xy, alpha)
