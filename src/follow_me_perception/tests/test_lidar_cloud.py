import math
import struct

import pytest
from sensor_msgs.msg import PointCloud2, PointField

from follow_me_perception.lidar_cloud import (
    cloud_cluster_to_candidate,
    cluster_cloud_points,
    decode_xyz_points,
    downsample_cloud_points,
    filter_cloud_points,
    pointcloud_to_candidates,
)


def _cloud_xyz(points):
    msg = PointCloud2()
    msg.height = 1
    msg.width = len(points)
    msg.is_bigendian = False
    msg.is_dense = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.data = b"".join(struct.pack("<fff", *point) for point in points)
    return msg


def test_decode_xyz_points_reads_cloud_payload():
    msg = _cloud_xyz([(1.0, 0.0, 0.1), (2.0, 0.5, -0.2)])
    points = decode_xyz_points(msg)
    assert len(points) == 2
    assert (points[0].x, points[0].y, points[0].z) == pytest.approx((1.0, 0.0, 0.1))
    assert (points[1].x, points[1].y, points[1].z) == pytest.approx((2.0, 0.5, -0.2))


def test_filter_cloud_points_applies_range_and_z_limits():
    msg = _cloud_xyz([(0.2, 0.0, 0.0), (1.0, 0.0, 0.6), (1.2, 0.1, 0.0)])
    points = filter_cloud_points(
        decode_xyz_points(msg),
        min_range_m=0.35,
        max_range_m=5.0,
        min_z_m=-0.3,
        max_z_m=0.3,
    )
    assert len(points) == 1
    assert points[0].x == pytest.approx(1.2)


def test_downsample_cloud_points_keeps_nearest_per_voxel():
    msg = _cloud_xyz([(1.0, 0.0, 0.0), (1.02, 0.01, 0.0), (1.4, 0.0, 0.0)])
    points = downsample_cloud_points(decode_xyz_points(msg), voxel_size_m=0.1)
    assert len(points) == 2


def test_cluster_cloud_points_groups_nearby_points():
    msg = _cloud_xyz(
        [
            (1.0, 0.0, 0.0),
            (1.05, 0.02, 0.0),
            (2.0, 1.0, 0.0),
            (2.05, 1.02, 0.0),
        ]
    )
    clusters = cluster_cloud_points(
        decode_xyz_points(msg), cluster_gap_m=0.1, min_cluster_points=2
    )
    assert len(clusters) == 2


def test_cloud_cluster_to_candidate_returns_planar_centroid():
    cluster = decode_xyz_points(_cloud_xyz([(1.0, 0.0, 0.0), (1.0, 0.2, 0.1)]))
    candidate = cloud_cluster_to_candidate(cluster)
    assert candidate.centroid_x == pytest.approx(1.0)
    assert candidate.centroid_y == pytest.approx(0.1)
    assert candidate.min_range_m == pytest.approx(1.0)
    assert candidate.bearing_rad == pytest.approx(math.atan2(0.1, 1.0))


def test_pointcloud_to_candidates_extracts_visible_clusters():
    msg = _cloud_xyz(
        [
            (1.0, 0.0, 0.0),
            (1.03, 0.02, 0.0),
            (1.06, 0.04, 0.0),
            (2.0, 1.0, 0.0),
            (2.02, 1.01, 0.0),
            (2.04, 1.03, 0.0),
        ]
    )
    candidates = pointcloud_to_candidates(
        msg,
        min_range_m=0.35,
        max_range_m=5.0,
        min_z_m=-0.3,
        max_z_m=0.3,
        voxel_size_m=0.01,
        cluster_gap_m=0.08,
        min_cluster_points=3,
    )
    assert len(candidates) == 2
    assert sorted(candidate.num_points for candidate in candidates) == [3, 3]
