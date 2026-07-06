"""Fuse camera identity lock with LiDAR geometry for follow target output."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Float32, Float32MultiArray, Int32, Int32MultiArray, String

DEFAULT_TARGET_POSE_TOPIC = "/follow/target_pose"
DEFAULT_TARGET_TWIST_TOPIC = "/follow/target_twist"


def controller_target_output_topics() -> tuple[str, str]:
    """Return the stable controller-facing target interface topics.

    `target_fusion` is the boundary that owns these outputs. Upstream source
    selection may evolve across milestones, but the controller-facing contract
    remains these two topics.
    """

    return DEFAULT_TARGET_POSE_TOPIC, DEFAULT_TARGET_TWIST_TOPIC


def planar_bearing(msg: PoseStamped) -> float:
    return math.atan2(msg.pose.position.y, msg.pose.position.x)


def select_lidar_candidate_index(
    candidate_bearings: list[float],
    candidate_ids: list[int],
    camera_bearing: float,
    threshold_rad: float,
    preferred_track_id: Optional[int] = None,
    acquisition_allowed: bool = True,
    switch_margin_rad: float = math.inf,
) -> Optional[int]:
    preferred_index = None
    preferred_error = None
    best_index = None
    best_error = None

    for idx, bearing in enumerate(candidate_bearings):
        bearing_error = abs(angle_diff(camera_bearing, bearing))
        if bearing_error > threshold_rad:
            continue
        if preferred_track_id is not None and candidate_ids[idx] == preferred_track_id:
            preferred_index = idx
            preferred_error = bearing_error
        if best_error is None or bearing_error < best_error:
            best_error = bearing_error
            best_index = idx

    if preferred_index is not None:
        if best_index is None or best_index == preferred_index:
            return preferred_index
        assert preferred_error is not None
        assert best_error is not None
        if best_error + switch_margin_rad >= preferred_error:
            return preferred_index
        return best_index

    if not acquisition_allowed:
        return None
    return best_index


def track_acquisition_allowed(
    camera_lock_state: str, preferred_track_id: Optional[int]
) -> bool:
    if camera_lock_state == "LOCKED":
        return True
    if camera_lock_state == "HOLDING":
        return preferred_track_id is not None
    return False


def angle_diff(a: float, b: float) -> float:
    diff = a - b
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return diff


class TargetFusion(Node):
    """Publish the stable controller-facing follow target interface."""

    def __init__(self) -> None:
        super().__init__("target_fusion")

        self.declare_parameter("camera_bearing_topic", "/follow/camera/bearing")
        self.declare_parameter("camera_lock_topic", "/follow/camera/lock_state")
        self.declare_parameter("camera_pose_topic", "/follow/camera/target_pose")
        self.declare_parameter("camera_twist_topic", "/follow/camera/target_twist")
        self.declare_parameter("lidar_pose_topic", "/follow/lidar/track_pose")
        self.declare_parameter("lidar_twist_topic", "/follow/lidar/track_twist")
        self.declare_parameter("lidar_state_topic", "/follow/lidar/state")
        self.declare_parameter("lidar_candidate_poses_topic", "/follow/lidar/candidate_poses")
        self.declare_parameter("lidar_candidate_ids_topic", "/follow/lidar/candidate_ids")
        self.declare_parameter(
            "lidar_candidate_velocities_topic", "/follow/lidar/candidate_velocities"
        )
        target_pose_topic, target_twist_topic = controller_target_output_topics()
        self.declare_parameter("target_pose_topic", target_pose_topic)
        self.declare_parameter("target_twist_topic", target_twist_topic)
        self.declare_parameter("bearing_match_threshold_rad", 0.55)
        self.declare_parameter("bearing_hold_threshold_rad", 0.8)
        self.declare_parameter("bearing_switch_margin_rad", 0.1)
        self.declare_parameter("camera_timeout_s", 0.5)
        self.declare_parameter("lidar_timeout_s", 0.5)
        self.declare_parameter("association_memory_timeout_s", 0.75)
        self.declare_parameter("fallback_to_camera", True)
        self.declare_parameter("output_frame", "base_footprint")

        self.bearing_match_threshold_rad = float(
            self.get_parameter("bearing_match_threshold_rad").value
        )
        self.bearing_hold_threshold_rad = float(
            self.get_parameter("bearing_hold_threshold_rad").value
        )
        self.bearing_switch_margin_rad = float(
            self.get_parameter("bearing_switch_margin_rad").value
        )
        self.camera_timeout_s = float(self.get_parameter("camera_timeout_s").value)
        self.lidar_timeout_s = float(self.get_parameter("lidar_timeout_s").value)
        self.association_memory_timeout_s = float(
            self.get_parameter("association_memory_timeout_s").value
        )
        self.fallback_to_camera = bool(self.get_parameter("fallback_to_camera").value)
        self.output_frame = str(self.get_parameter("output_frame").value)

        self.target_pose_pub = self.create_publisher(
            PoseStamped, str(self.get_parameter("target_pose_topic").value), 10
        )
        self.target_twist_pub = self.create_publisher(
            TwistStamped, str(self.get_parameter("target_twist_topic").value), 10
        )
        self.fusion_state_pub = self.create_publisher(
            String, "/follow/debug/fusion_state", 10
        )
        self.fused_track_id_pub = self.create_publisher(
            Int32, "/follow/debug/fused_track_id", 10
        )

        self.create_subscription(
            Float32,
            str(self.get_parameter("camera_bearing_topic").value),
            self._camera_bearing_cb,
            10,
        )
        self.create_subscription(
            String,
            str(self.get_parameter("camera_lock_topic").value),
            self._camera_lock_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("camera_pose_topic").value),
            self._camera_pose_cb,
            10,
        )
        self.create_subscription(
            TwistStamped,
            str(self.get_parameter("camera_twist_topic").value),
            self._camera_twist_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("lidar_pose_topic").value),
            self._lidar_pose_cb,
            10,
        )
        self.create_subscription(
            TwistStamped,
            str(self.get_parameter("lidar_twist_topic").value),
            self._lidar_twist_cb,
            10,
        )
        self.create_subscription(
            String,
            str(self.get_parameter("lidar_state_topic").value),
            self._lidar_state_cb,
            10,
        )
        self.create_subscription(
            PoseArray,
            str(self.get_parameter("lidar_candidate_poses_topic").value),
            self._lidar_candidate_poses_cb,
            10,
        )
        self.create_subscription(
            Int32MultiArray,
            str(self.get_parameter("lidar_candidate_ids_topic").value),
            self._lidar_candidate_ids_cb,
            10,
        )
        self.create_subscription(
            Float32MultiArray,
            str(self.get_parameter("lidar_candidate_velocities_topic").value),
            self._lidar_candidate_velocities_cb,
            10,
        )

        self.camera_bearing: Optional[float] = None
        self.camera_lock_state = "SEARCHING"
        self.camera_pose: Optional[PoseStamped] = None
        self.camera_twist: Optional[TwistStamped] = None
        self.lidar_pose: Optional[PoseStamped] = None
        self.lidar_twist: Optional[TwistStamped] = None
        self.lidar_state = "SEARCHING"
        self.lidar_candidate_poses: Optional[PoseArray] = None
        self.lidar_candidate_ids: list[int] = []
        self.lidar_candidate_velocities: list[tuple[float, float]] = []
        self.last_camera_update: Optional[Time] = None
        self.last_lidar_update: Optional[Time] = None
        self.using_lidar = False
        self.last_fused_track_id: Optional[int] = None
        self.last_fused_pose: Optional[PoseStamped] = None
        self.last_fused_twist: Optional[TwistStamped] = None
        self.last_association_time: Optional[Time] = None
        self.last_state = ""

        self.create_timer(0.05, self._fusion_cb)
        self._publish_state("SEARCHING")
        self.get_logger().info("Target fusion ready")

    def _camera_bearing_cb(self, msg: Float32) -> None:
        self.camera_bearing = float(msg.data)
        self.last_camera_update = self.get_clock().now()

    def _camera_lock_cb(self, msg: String) -> None:
        self.camera_lock_state = msg.data

    def _camera_pose_cb(self, msg: PoseStamped) -> None:
        self.camera_pose = msg
        self.last_camera_update = self.get_clock().now()

    def _camera_twist_cb(self, msg: TwistStamped) -> None:
        self.camera_twist = msg

    def _lidar_pose_cb(self, msg: PoseStamped) -> None:
        self.lidar_pose = msg
        self.last_lidar_update = self.get_clock().now()

    def _lidar_twist_cb(self, msg: TwistStamped) -> None:
        self.lidar_twist = msg

    def _lidar_state_cb(self, msg: String) -> None:
        self.lidar_state = msg.data

    def _lidar_candidate_poses_cb(self, msg: PoseArray) -> None:
        self.lidar_candidate_poses = msg
        self.last_lidar_update = self.get_clock().now()

    def _lidar_candidate_ids_cb(self, msg: Int32MultiArray) -> None:
        self.lidar_candidate_ids = [int(value) for value in msg.data]

    def _lidar_candidate_velocities_cb(self, msg: Float32MultiArray) -> None:
        values = list(msg.data)
        self.lidar_candidate_velocities = [
            (float(values[idx]), float(values[idx + 1]))
            for idx in range(0, len(values) - 1, 2)
        ]

    def _fusion_cb(self) -> None:
        now = self.get_clock().now()
        camera_fresh = (
            self.camera_pose is not None
            and self.last_camera_update is not None
            and (now - self.last_camera_update).nanoseconds / 1e9 <= self.camera_timeout_s
        )
        lidar_fresh = (
            (self.lidar_candidate_poses is not None or self.lidar_pose is not None)
            and self.last_lidar_update is not None
            and (now - self.last_lidar_update).nanoseconds / 1e9 <= self.lidar_timeout_s
        )

        if camera_fresh and lidar_fresh and self.camera_bearing is not None:
            fused_pose, fused_twist, fused_track_id = self._choose_lidar_match()
            if fused_pose is not None:
                self.using_lidar = True
                self.last_fused_track_id = fused_track_id
                self.last_fused_pose = fused_pose
                self.last_fused_twist = fused_twist
                self.last_association_time = now
                self.target_pose_pub.publish(fused_pose)
                if fused_twist is not None:
                    self.target_twist_pub.publish(fused_twist)
                self.fused_track_id_pub.publish(Int32(data=int(fused_track_id or -1)))
                self._publish_state("FUSED_LIDAR")
                return

        self.using_lidar = False
        if not self._association_memory_valid(now):
            self.last_fused_track_id = None
            self.last_fused_pose = None
            self.last_fused_twist = None
            self.last_association_time = None
        self.fused_track_id_pub.publish(Int32(data=-1))
        if camera_fresh and self.fallback_to_camera and self.camera_pose is not None:
            self.camera_pose.header.frame_id = self.output_frame
            self.target_pose_pub.publish(self.camera_pose)
            if self.camera_twist is not None:
                self.camera_twist.header.frame_id = self.output_frame
                self.target_twist_pub.publish(self.camera_twist)
            self._publish_state("CAMERA_FALLBACK")
            return

        self._publish_state("SEARCHING")

    def _choose_lidar_match(
        self,
    ) -> tuple[Optional[PoseStamped], Optional[TwistStamped], Optional[int]]:
        if self.camera_lock_state not in {"LOCKED", "HOLDING"}:
            return None, None, None
        if self.lidar_candidate_poses is not None:
            candidate = self._choose_candidate_from_arrays()
            if candidate is not None:
                return candidate
        if self.lidar_pose is None:
            return None, None, None

        lidar_bearing = planar_bearing(self.lidar_pose)
        bearing_error = abs(self._angle_diff(self.camera_bearing, lidar_bearing))
        threshold = (
            self.bearing_hold_threshold_rad
            if self.using_lidar
            else self.bearing_match_threshold_rad
        )
        if bearing_error > threshold:
            return None, None, None
        return self.lidar_pose, self.lidar_twist, None

    def _choose_candidate_from_arrays(
        self,
    ) -> tuple[Optional[PoseStamped], Optional[TwistStamped], Optional[int]] | None:
        assert self.camera_bearing is not None
        poses = self.lidar_candidate_poses
        if poses is None or not poses.poses:
            return None
        if len(self.lidar_candidate_ids) != len(poses.poses):
            return None
        if self.lidar_candidate_velocities and len(self.lidar_candidate_velocities) != len(
            poses.poses
        ):
            return None

        threshold = (
            self.bearing_hold_threshold_rad
            if self.last_fused_track_id is not None
            else self.bearing_match_threshold_rad
        )
        candidate_bearings = [
            math.atan2(pose.position.y, pose.position.x) for pose in poses.poses
        ]
        selected_index = select_lidar_candidate_index(
            candidate_bearings,
            self.lidar_candidate_ids,
            self.camera_bearing,
            threshold,
            preferred_track_id=self.last_fused_track_id,
            acquisition_allowed=track_acquisition_allowed(
                self.camera_lock_state, self.last_fused_track_id
            ),
            switch_margin_rad=self.bearing_switch_margin_rad,
        )
        if selected_index is None:
            return None

        pose_msg = PoseStamped()
        pose_msg.header = poses.header
        pose_msg.header.frame_id = self.output_frame
        pose_msg.pose = poses.poses[selected_index]
        twist_msg = None
        if self.lidar_candidate_velocities:
            velocity_x, velocity_y = self.lidar_candidate_velocities[selected_index]
            twist_msg = TwistStamped()
            twist_msg.header = poses.header
            twist_msg.header.frame_id = self.output_frame
            twist_msg.twist.linear.x = velocity_x
            twist_msg.twist.linear.y = velocity_y
        return pose_msg, twist_msg, self.lidar_candidate_ids[selected_index]

    def _publish_state(self, state: str) -> None:
        if state == self.last_state:
            return
        self.last_state = state
        self.fusion_state_pub.publish(String(data=state))

    def _association_memory_valid(self, now: Time) -> bool:
        if self.last_fused_track_id is None or self.last_association_time is None:
            return False
        age_s = (now - self.last_association_time).nanoseconds / 1e9
        return age_s <= self.association_memory_timeout_s

    def _angle_diff(self, a: float, b: float) -> float:
        return angle_diff(a, b)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetFusion()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
