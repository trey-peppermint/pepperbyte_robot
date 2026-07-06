from follow_me_perception.target_fusion import (
    DEFAULT_TARGET_POSE_TOPIC,
    DEFAULT_TARGET_TWIST_TOPIC,
    controller_target_output_topics,
    select_lidar_candidate_index,
    track_acquisition_allowed,
)


def test_controller_target_output_topics_match_stable_interface():
    assert controller_target_output_topics() == (
        "/follow/target_pose",
        "/follow/target_twist",
    )
    assert DEFAULT_TARGET_POSE_TOPIC == "/follow/target_pose"
    assert DEFAULT_TARGET_TWIST_TOPIC == "/follow/target_twist"


def test_select_lidar_candidate_index_prefers_smallest_bearing_error():
    index = select_lidar_candidate_index(
        candidate_bearings=[-0.6, 0.12, 0.45],
        candidate_ids=[1, 2, 3],
        camera_bearing=0.05,
        threshold_rad=0.3,
    )
    assert index == 1


def test_select_lidar_candidate_index_respects_preferred_track_id_within_hold_threshold():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.04, 0.18],
        candidate_ids=[7, 8],
        camera_bearing=0.1,
        threshold_rad=0.2,
        preferred_track_id=8,
    )
    assert index == 1


def test_select_lidar_candidate_index_returns_none_when_no_candidate_matches():
    index = select_lidar_candidate_index(
        candidate_bearings=[-1.0, 0.9],
        candidate_ids=[1, 2],
        camera_bearing=0.0,
        threshold_rad=0.25,
    )
    assert index is None


def test_select_lidar_candidate_index_ignores_non_preferred_match_outside_threshold():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.02, 0.5],
        candidate_ids=[3, 4],
        camera_bearing=0.0,
        threshold_rad=0.1,
        preferred_track_id=4,
    )
    assert index == 0


def test_select_lidar_candidate_index_uses_hold_threshold_for_preferred_track():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.72],
        candidate_ids=[9],
        camera_bearing=0.0,
        threshold_rad=0.8,
        preferred_track_id=9,
    )
    assert index == 0


def test_select_lidar_candidate_index_keeps_preferred_track_without_clear_winner():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.18, 0.12],
        candidate_ids=[10, 11],
        camera_bearing=0.0,
        threshold_rad=0.3,
        preferred_track_id=10,
        switch_margin_rad=0.08,
    )
    assert index == 0


def test_select_lidar_candidate_index_switches_when_new_candidate_is_clearly_better():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.24, 0.05],
        candidate_ids=[10, 11],
        camera_bearing=0.0,
        threshold_rad=0.3,
        preferred_track_id=10,
        switch_margin_rad=0.08,
    )
    assert index == 1


def test_select_lidar_candidate_index_does_not_acquire_new_track_while_holding():
    index = select_lidar_candidate_index(
        candidate_bearings=[0.06],
        candidate_ids=[12],
        camera_bearing=0.0,
        threshold_rad=0.3,
        acquisition_allowed=False,
    )
    assert index is None


def test_track_acquisition_allowed_allows_locked_state_to_acquire():
    assert track_acquisition_allowed("LOCKED", preferred_track_id=None) is True


def test_track_acquisition_allowed_requires_existing_track_when_holding():
    assert track_acquisition_allowed("HOLDING", preferred_track_id=None) is False
    assert track_acquisition_allowed("HOLDING", preferred_track_id=14) is True


def test_track_acquisition_allowed_rejects_searching_state():
    assert track_acquisition_allowed("SEARCHING", preferred_track_id=14) is False
