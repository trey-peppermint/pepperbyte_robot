"""Pure geometry helpers for camera-only follow-me perception."""

from __future__ import annotations

import math


def normalized_bbox_center(image_width: int, x1: float, x2: float) -> float:
    """Return horizontal bbox center normalized to [-1, 1]."""
    if image_width <= 0:
        raise ValueError("image_width must be positive")
    center_x = (x1 + x2) / 2.0
    return (center_x - image_width / 2.0) / (image_width / 2.0)


def focal_length_pixels(image_width: int, camera_hfov: float) -> float:
    """Compute focal length in pixels from horizontal FOV."""
    if image_width <= 0:
        raise ValueError("image_width must be positive")
    if camera_hfov <= 0.0 or camera_hfov >= math.pi:
        raise ValueError("camera_hfov must be between 0 and pi")
    return (image_width / 2.0) / math.tan(camera_hfov / 2.0)


def range_from_bbox_height(
    bbox_height: float,
    image_width: int,
    camera_hfov: float,
    person_height: float,
    fallback_distance: float = 10.0,
) -> float:
    """Estimate distance from apparent person height in the image."""
    if bbox_height <= 10.0:
        return fallback_distance
    focal_px = focal_length_pixels(image_width, camera_hfov)
    return (person_height * focal_px) / bbox_height


def bearing_from_normalized_x(norm_x: float, camera_hfov: float) -> float:
    """Map normalized horizontal offset to a bearing in radians."""
    return norm_x * (camera_hfov / 2.0)


def planar_pose_from_range_bearing(distance: float, bearing: float) -> tuple[float, float]:
    """Convert polar target position to base-frame planar coordinates."""
    return distance * math.cos(bearing), distance * math.sin(bearing)
