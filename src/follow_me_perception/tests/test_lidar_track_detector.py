from geometry_msgs.msg import TransformStamped
import pytest

from follow_me_perception.lidar_cloud import CloudPoint
from follow_me_perception.lidar_track_detector import (
    resolve_cloud_source_frame,
    transform_cloud_point,
)


def _transform(
    *,
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    qx: float = 0.0,
    qy: float = 0.0,
    qz: float = 0.0,
    qw: float = 1.0,
) -> TransformStamped:
    msg = TransformStamped()
    msg.transform.translation.x = tx
    msg.transform.translation.y = ty
    msg.transform.translation.z = tz
    msg.transform.rotation.x = qx
    msg.transform.rotation.y = qy
    msg.transform.rotation.z = qz
    msg.transform.rotation.w = qw
    return msg


def test_transform_cloud_point_applies_translation():
    point = CloudPoint(x=1.0, y=2.0, z=0.5)
    transformed = transform_cloud_point(point, _transform(tx=0.3, ty=-0.2, tz=0.1))
    assert transformed.x == 1.3
    assert transformed.y == 1.8
    assert transformed.z == 0.6


def test_transform_cloud_point_applies_yaw_rotation():
    point = CloudPoint(x=1.0, y=0.0, z=0.0)
    transformed = transform_cloud_point(
        point,
        _transform(qz=0.7071067811865475, qw=0.7071067811865476),
    )
    assert transformed.x == pytest.approx(0.0)
    assert transformed.y == pytest.approx(1.0)
    assert transformed.z == pytest.approx(0.0)


def test_resolve_cloud_source_frame_prefers_override():
    assert resolve_cloud_source_frame("diffbot/base_footprint/lidar", "lidar_link") == "lidar_link"


def test_resolve_cloud_source_frame_falls_back_to_message_frame():
    assert resolve_cloud_source_frame("diffbot/base_footprint/lidar", "") == "diffbot/base_footprint/lidar"
