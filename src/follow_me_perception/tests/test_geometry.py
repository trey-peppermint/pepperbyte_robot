import math

import pytest

from follow_me_perception.geometry import (
    bearing_from_normalized_x,
    focal_length_pixels,
    normalized_bbox_center,
    planar_pose_from_range_bearing,
    range_from_bbox_height,
)


def test_normalized_bbox_center_is_zero_in_image_middle():
    assert normalized_bbox_center(640, 270.0, 370.0) == pytest.approx(0.0)


def test_normalized_bbox_center_is_negative_left_of_center():
    assert normalized_bbox_center(640, 0.0, 64.0) < 0.0


def test_focal_length_pixels_matches_expected_value():
    focal_px = focal_length_pixels(640, math.radians(80.0))
    assert focal_px == pytest.approx(381.361, rel=1e-3)


def test_range_from_bbox_height_uses_fallback_for_small_boxes():
    distance = range_from_bbox_height(
        bbox_height=8.0,
        image_width=640,
        camera_hfov=math.radians(80.0),
        person_height=1.55,
    )
    assert distance == pytest.approx(10.0)


def test_range_from_bbox_height_estimates_reasonable_distance():
    distance = range_from_bbox_height(
        bbox_height=200.0,
        image_width=640,
        camera_hfov=math.radians(80.0),
        person_height=1.55,
    )
    assert distance == pytest.approx(2.955, rel=1e-3)


def test_bearing_from_normalized_x_scales_with_hfov():
    bearing = bearing_from_normalized_x(0.5, math.radians(80.0))
    assert bearing == pytest.approx(math.radians(20.0))


def test_planar_pose_from_range_bearing_projects_forward_left():
    x, y = planar_pose_from_range_bearing(2.0, math.radians(30.0))
    assert x == pytest.approx(1.732, rel=1e-3)
    assert y == pytest.approx(1.0, rel=1e-3)
