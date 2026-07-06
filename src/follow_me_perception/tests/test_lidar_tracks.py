import math

from follow_me_perception.lidar_tracks import (
    choose_initial_candidate,
    choose_matched_candidate,
    cluster_scan_points,
    cluster_to_candidate,
    scan_to_points,
)


def test_scan_to_points_converts_valid_ranges_and_preserves_invalids():
    points = scan_to_points(
        ranges=[1.0, float("inf"), 1.0],
        angle_min=-math.pi / 4.0,
        angle_increment=math.pi / 4.0,
        range_min=0.1,
        range_max=5.0,
    )
    assert points[0] is not None
    assert points[1] is None
    assert points[2] is not None


def test_cluster_scan_points_splits_on_invalid_gap():
    points = scan_to_points(
        ranges=[1.0, 1.02, float("inf"), 1.0, 1.01],
        angle_min=0.0,
        angle_increment=0.01,
        range_min=0.1,
        range_max=5.0,
    )
    clusters = cluster_scan_points(points, cluster_gap_m=0.2, min_cluster_points=2)
    assert len(clusters) == 2
    assert [len(cluster) for cluster in clusters] == [2, 2]


def test_cluster_to_candidate_returns_centroid_and_bearing():
    points = scan_to_points(
        ranges=[1.0, 1.0, 1.0],
        angle_min=-0.1,
        angle_increment=0.1,
        range_min=0.1,
        range_max=5.0,
    )
    cluster = [point for point in points if point is not None]
    candidate = cluster_to_candidate(cluster)
    assert candidate.num_points == 3
    assert candidate.min_range_m == 1.0
    assert abs(candidate.bearing_rad) < 0.05


def test_choose_initial_candidate_prefers_nearest_forward_cluster():
    left = cluster_to_candidate(
        [point for point in scan_to_points([1.5, 1.5], 0.8, 0.01, 0.1, 5.0) if point is not None]
    )
    front = cluster_to_candidate(
        [point for point in scan_to_points([0.9, 0.9], 0.0, 0.01, 0.1, 5.0) if point is not None]
    )
    candidate = choose_initial_candidate([left, front], max_abs_bearing_rad=1.0, min_range_m=0.35)
    assert candidate == front


def test_choose_matched_candidate_prefers_closest_to_previous_track():
    a = cluster_to_candidate(
        [point for point in scan_to_points([1.0, 1.0], 0.0, 0.01, 0.1, 5.0) if point is not None]
    )
    b = cluster_to_candidate(
        [point for point in scan_to_points([1.0, 1.0], 0.6, 0.01, 0.1, 5.0) if point is not None]
    )
    matched = choose_matched_candidate([a, b], previous_xy=(1.0, 0.0), match_distance_m=0.5)
    assert matched == a
