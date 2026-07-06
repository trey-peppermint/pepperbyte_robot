"""Pure helpers for 2D LiDAR clustering and simple track selection."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ScanPoint:
    x: float
    y: float
    range_m: float
    angle_rad: float


@dataclass(frozen=True)
class ClusterCandidate:
    centroid_x: float
    centroid_y: float
    min_range_m: float
    bearing_rad: float
    num_points: int


def is_valid_range(value: float, range_min: float, range_max: float) -> bool:
    return math.isfinite(value) and range_min < value < range_max


def scan_to_points(
    ranges: list[float], angle_min: float, angle_increment: float, range_min: float, range_max: float
) -> list[ScanPoint | None]:
    points: list[ScanPoint | None] = []
    for idx, rng in enumerate(ranges):
        if not is_valid_range(rng, range_min, range_max):
            points.append(None)
            continue
        angle = angle_min + idx * angle_increment
        points.append(
            ScanPoint(
                x=rng * math.cos(angle),
                y=rng * math.sin(angle),
                range_m=rng,
                angle_rad=angle,
            )
        )
    return points


def cluster_scan_points(
    points: list[ScanPoint | None], cluster_gap_m: float, min_cluster_points: int
) -> list[list[ScanPoint]]:
    clusters: list[list[ScanPoint]] = []
    current: list[ScanPoint] = []
    prev: ScanPoint | None = None
    for point in points:
        if point is None:
            if len(current) >= min_cluster_points:
                clusters.append(current)
            current = []
            prev = None
            continue
        if prev is None:
            current = [point]
        else:
            gap = math.hypot(point.x - prev.x, point.y - prev.y)
            if gap <= cluster_gap_m:
                current.append(point)
            else:
                if len(current) >= min_cluster_points:
                    clusters.append(current)
                current = [point]
        prev = point
    if len(current) >= min_cluster_points:
        clusters.append(current)
    return clusters


def cluster_to_candidate(cluster: list[ScanPoint]) -> ClusterCandidate:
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


def choose_initial_candidate(
    candidates: list[ClusterCandidate], max_abs_bearing_rad: float, min_range_m: float
) -> ClusterCandidate | None:
    filtered = [
        candidate
        for candidate in candidates
        if abs(candidate.bearing_rad) <= max_abs_bearing_rad
        and candidate.min_range_m >= min_range_m
    ]
    if not filtered:
        return None
    return min(filtered, key=lambda candidate: candidate.min_range_m)


def choose_matched_candidate(
    candidates: list[ClusterCandidate],
    previous_xy: tuple[float, float],
    match_distance_m: float,
) -> ClusterCandidate | None:
    best_candidate = None
    best_distance = None
    for candidate in candidates:
        distance = math.hypot(
            candidate.centroid_x - previous_xy[0],
            candidate.centroid_y - previous_xy[1],
        )
        if distance > match_distance_m:
            continue
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_candidate = candidate
    return best_candidate
