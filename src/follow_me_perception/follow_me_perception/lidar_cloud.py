"""Helpers for PointCloud2-based LiDAR candidate extraction."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from sensor_msgs.msg import PointCloud2, PointField

from follow_me_perception.lidar_tracks import ClusterCandidate


@dataclass(frozen=True)
class CloudPoint:
    x: float
    y: float
    z: float

    @property
    def range_m(self) -> float:
        return math.hypot(self.x, self.y)


_STRUCT_FORMATS = {
    PointField.INT8: "b",
    PointField.UINT8: "B",
    PointField.INT16: "h",
    PointField.UINT16: "H",
    PointField.INT32: "i",
    PointField.UINT32: "I",
    PointField.FLOAT32: "f",
    PointField.FLOAT64: "d",
}


def decode_xyz_points(msg: PointCloud2) -> list[CloudPoint]:
    fields = {field.name: field for field in msg.fields}
    if not {"x", "y", "z"}.issubset(fields):
        return []

    endian = ">" if msg.is_bigendian else "<"
    x_field = fields["x"]
    y_field = fields["y"]
    z_field = fields["z"]
    x_format = _STRUCT_FORMATS.get(x_field.datatype)
    y_format = _STRUCT_FORMATS.get(y_field.datatype)
    z_format = _STRUCT_FORMATS.get(z_field.datatype)
    if x_format is None or y_format is None or z_format is None:
        return []

    x_unpack = struct.Struct(endian + x_format).unpack_from
    y_unpack = struct.Struct(endian + y_format).unpack_from
    z_unpack = struct.Struct(endian + z_format).unpack_from

    points: list[CloudPoint] = []
    for row in range(max(1, msg.height)):
        row_offset = row * msg.row_step
        for col in range(msg.width):
            offset = row_offset + col * msg.point_step
            x = float(x_unpack(msg.data, offset + x_field.offset)[0])
            y = float(y_unpack(msg.data, offset + y_field.offset)[0])
            z = float(z_unpack(msg.data, offset + z_field.offset)[0])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            points.append(CloudPoint(x=x, y=y, z=z))
    return points


def filter_cloud_points(
    points: list[CloudPoint],
    min_range_m: float,
    max_range_m: float,
    min_z_m: float,
    max_z_m: float,
) -> list[CloudPoint]:
    filtered: list[CloudPoint] = []
    for point in points:
        range_m = point.range_m
        if range_m < min_range_m or range_m > max_range_m:
            continue
        if point.z < min_z_m or point.z > max_z_m:
            continue
        filtered.append(point)
    return filtered


def downsample_cloud_points(
    points: list[CloudPoint], voxel_size_m: float
) -> list[CloudPoint]:
    if voxel_size_m <= 1e-6:
        return list(points)

    voxels: dict[tuple[int, int], CloudPoint] = {}
    for point in points:
        key = (
            int(math.floor(point.x / voxel_size_m)),
            int(math.floor(point.y / voxel_size_m)),
        )
        existing = voxels.get(key)
        if existing is None or point.range_m < existing.range_m:
            voxels[key] = point
    return list(voxels.values())


def cluster_cloud_points(
    points: list[CloudPoint], cluster_gap_m: float, min_cluster_points: int
) -> list[list[CloudPoint]]:
    if not points:
        return []

    remaining = list(range(len(points)))
    clusters: list[list[CloudPoint]] = []
    gap_sq = cluster_gap_m * cluster_gap_m

    while remaining:
        seed = remaining.pop()
        queue = [seed]
        cluster_indices = [seed]

        while queue:
            current_idx = queue.pop()
            current = points[current_idx]
            matched: list[int] = []
            next_remaining: list[int] = []
            for idx in remaining:
                candidate = points[idx]
                dx = candidate.x - current.x
                dy = candidate.y - current.y
                if dx * dx + dy * dy <= gap_sq:
                    matched.append(idx)
                else:
                    next_remaining.append(idx)
            remaining = next_remaining
            queue.extend(matched)
            cluster_indices.extend(matched)

        if len(cluster_indices) >= min_cluster_points:
            clusters.append([points[idx] for idx in cluster_indices])

    return clusters


def cloud_cluster_to_candidate(cluster: list[CloudPoint]) -> ClusterCandidate:
    centroid_x = sum(point.x for point in cluster) / len(cluster)
    centroid_y = sum(point.y for point in cluster) / len(cluster)
    min_range_m = min(point.range_m for point in cluster)
    return ClusterCandidate(
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        min_range_m=min_range_m,
        bearing_rad=math.atan2(centroid_y, centroid_x),
        num_points=len(cluster),
    )


def pointcloud_to_candidates(
    msg: PointCloud2,
    *,
    min_range_m: float,
    max_range_m: float,
    min_z_m: float,
    max_z_m: float,
    voxel_size_m: float,
    cluster_gap_m: float,
    min_cluster_points: int,
) -> list[ClusterCandidate]:
    points = decode_xyz_points(msg)
    points = filter_cloud_points(
        points,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
        min_z_m=min_z_m,
        max_z_m=max_z_m,
    )
    points = downsample_cloud_points(points, voxel_size_m=voxel_size_m)
    clusters = cluster_cloud_points(
        points,
        cluster_gap_m=cluster_gap_m,
        min_cluster_points=min_cluster_points,
    )
    return [cloud_cluster_to_candidate(cluster) for cluster in clusters]
