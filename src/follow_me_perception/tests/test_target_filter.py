import pytest

from follow_me_perception.target_filter import (
    blend_velocity,
    blend_xy,
    compute_ema_alpha,
    measurement_jump,
    measurement_speed,
    should_reject_measurement,
)


def test_compute_ema_alpha_clamps_to_one_for_zero_tau():
    assert compute_ema_alpha(0.1, 0.0) == pytest.approx(1.0)


def test_compute_ema_alpha_grows_with_dt():
    alpha_small = compute_ema_alpha(0.05, 0.35)
    alpha_large = compute_ema_alpha(0.2, 0.35)
    assert 0.0 < alpha_small < alpha_large < 1.0


def test_blend_xy_moves_toward_measurement():
    blended = blend_xy((0.0, 0.0), (2.0, -2.0), 0.25)
    assert blended == pytest.approx((0.5, -0.5))


def test_measurement_jump_is_euclidean_distance():
    assert measurement_jump((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)


def test_measurement_speed_uses_distance_over_time():
    assert measurement_speed((0.0, 0.0), (3.0, 4.0), 2.0) == pytest.approx(2.5)


def test_reject_measurement_when_jump_exceeds_limit():
    assert should_reject_measurement((0.0, 0.0), (2.0, 0.0), 1.0, 1.0, 10.0)


def test_reject_measurement_when_speed_exceeds_limit():
    assert should_reject_measurement((0.0, 0.0), (0.6, 0.0), 0.1, 10.0, 2.0)


def test_accept_measurement_when_jump_and_speed_are_reasonable():
    assert not should_reject_measurement((1.0, 1.0), (1.15, 1.05), 0.2, 0.5, 2.0)


def test_blend_velocity_reuses_xy_blend():
    assert blend_velocity((1.0, -1.0), (3.0, 1.0), 0.5) == pytest.approx((2.0, 0.0))
