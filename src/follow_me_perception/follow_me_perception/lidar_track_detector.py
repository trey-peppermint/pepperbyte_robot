"""LiDAR-based 2D track extraction for follow-me."""

from __future__ import annotations

from dataclasses import dataclass
import math

import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Float32MultiArray, Int32, Int32MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from follow_me_perception.lidar_cloud import (
    CloudPoint,
    cloud_cluster_to_candidate,
    cluster_cloud_points,
    decode_xyz_points,
    downsample_cloud_points,
    filter_cloud_points,
)
from follow_me_perception.lidar_tracks import (
    ClusterCandidate,
    choose_initial_candidate,
    choose_matched_candidate,
    cluster_scan_points,
    cluster_to_candidate,
    scan_to_points,
)
from follow_me_perception.target_filter import blend_velocity, compute_ema_alpha


@dataclass
class ActiveTrack:
    track_id: int
    x: float
    y: float
    velocity_x: float
    velocity_y: float
    last_time_s: float


@dataclass
class TrackMatch:
    track: ActiveTrack
    candidate: ClusterCandidate


def _rotate_xy_by_quaternion(x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    return (
        (1.0 - 2.0 * (yy + zz)) * x + 2.0 * (xy - wz) * y + 2.0 * (xz + wy) * z,
        2.0 * (xy + wz) * x + (1.0 - 2.0 * (xx + zz)) * y + 2.0 * (yz - wx) * z,
        2.0 * (xz - wy) * x + 2.0 * (yz + wx) * y + (1.0 - 2.0 * (xx + yy)) * z,
    )


def transform_cloud_point(point: CloudPoint, transform) -> CloudPoint:
    rotation = transform.transform.rotation
    translation = transform.transform.translation
    tx, ty, tz = _rotate_xy_by_quaternion(
        point.x,
        point.y,
        point.z,
        rotation.x,
        rotation.y,
        rotation.z,
        rotation.w,
    )
    return CloudPoint(
        x=tx + translation.x,
        y=ty + translation.y,
        z=tz + translation.z,
    )


def resolve_cloud_source_frame(msg_frame_id: str, override_frame_id: str) -> str:
    return override_frame_id if override_frame_id else msg_frame_id


class LidarTrackDetector(Node):
    """Extract a stable primary LiDAR track and publish debug candidates."""

    def __init__(self) -> None:
        super().__init__("lidar_track_detector")

        self.declare_parameter("lidar_input_mode", "scan")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("cloud_topic", "/scan/points")
        self.declare_parameter("cloud_frame_override", "")
        self.declare_parameter("output_frame", "base_footprint")
        self.declare_parameter("cluster_gap_m", 0.12)
        self.declare_parameter("min_cluster_points", 3)
        self.declare_parameter("pointcloud_min_cluster_points", 8)
        self.declare_parameter("pointcloud_voxel_size_m", 0.08)
        self.declare_parameter("pointcloud_min_range_m", 0.35)
        self.declare_parameter("pointcloud_max_range_m", 8.0)
        self.declare_parameter("pointcloud_min_z_m", -0.35)
        self.declare_parameter("pointcloud_max_z_m", 0.35)
        self.declare_parameter("match_distance_m", 0.75)
        self.declare_parameter("initial_max_abs_bearing_rad", 1.57)
        self.declare_parameter("min_track_range_m", 0.35)
        self.declare_parameter("lost_timeout_s", 0.6)
        self.declare_parameter("velocity_filter_tau_s", 0.35)

        self.lidar_input_mode = str(self.get_parameter("lidar_input_mode").value)
        self.scan_topic = str(self.get_parameter("scan_topic").value)
        self.cloud_topic = str(self.get_parameter("cloud_topic").value)
        self.cloud_frame_override = str(
            self.get_parameter("cloud_frame_override").value
        )
        self.output_frame = str(self.get_parameter("output_frame").value)
        self.cluster_gap_m = float(self.get_parameter("cluster_gap_m").value)
        self.min_cluster_points = int(self.get_parameter("min_cluster_points").value)
        self.pointcloud_min_cluster_points = int(
            self.get_parameter("pointcloud_min_cluster_points").value
        )
        self.pointcloud_voxel_size_m = float(
            self.get_parameter("pointcloud_voxel_size_m").value
        )
        self.pointcloud_min_range_m = float(
            self.get_parameter("pointcloud_min_range_m").value
        )
        self.pointcloud_max_range_m = float(
            self.get_parameter("pointcloud_max_range_m").value
        )
        self.pointcloud_min_z_m = float(
            self.get_parameter("pointcloud_min_z_m").value
        )
        self.pointcloud_max_z_m = float(
            self.get_parameter("pointcloud_max_z_m").value
        )
        self.match_distance_m = float(self.get_parameter("match_distance_m").value)
        self.initial_max_abs_bearing_rad = float(
            self.get_parameter("initial_max_abs_bearing_rad").value
        )
        self.min_track_range_m = float(self.get_parameter("min_track_range_m").value)
        self.lost_timeout_s = float(self.get_parameter("lost_timeout_s").value)
        self.velocity_filter_tau_s = float(
            self.get_parameter("velocity_filter_tau_s").value
        )

        self.track_pose_pub = self.create_publisher(
            PoseStamped, "/follow/lidar/track_pose", 10
        )
        self.track_twist_pub = self.create_publisher(
            TwistStamped, "/follow/lidar/track_twist", 10
        )
        self.track_id_pub = self.create_publisher(Int32, "/follow/lidar/track_id", 10)
        self.track_state_pub = self.create_publisher(String, "/follow/lidar/state", 10)
        self.track_markers_pub = self.create_publisher(
            MarkerArray, "/follow/debug/lidar_tracks", 10
        )
        self.candidate_poses_pub = self.create_publisher(
            PoseArray, "/follow/lidar/candidate_poses", 10
        )
        self.candidate_ids_pub = self.create_publisher(
            Int32MultiArray, "/follow/lidar/candidate_ids", 10
        )
        self.candidate_velocities_pub = self.create_publisher(
            Float32MultiArray, "/follow/lidar/candidate_velocities", 10
        )
        self.tf_buffer = Buffer(cache_time=Duration(seconds=5.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._last_tf_warning_s = 0.0

        if self.lidar_input_mode == "pointcloud":
            self.create_subscription(
                PointCloud2, self.cloud_topic, self._cloud_cb, 10
            )
        else:
            self.create_subscription(LaserScan, self.scan_topic, self._scan_cb, 10)
        self.create_timer(0.1, self._stale_check_cb)

        self.active_tracks: list[ActiveTrack] = []
        self.primary_track_id: int | None = None
        self.next_track_id = 1
        self.last_state = ""
        self.get_logger().info(
            "Lidar track detector ready "
            f"mode={self.lidar_input_mode} "
            f"scan={self.scan_topic} cloud={self.cloud_topic} "
            f"cloud_frame_override={self.cloud_frame_override or '<none>'} "
            f"frame={self.output_frame}"
        )
        self._publish_state("SEARCHING")

    def _scan_cb(self, msg: LaserScan) -> None:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds / 1e9
        points = scan_to_points(
            list(msg.ranges),
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
        )
        clusters = cluster_scan_points(
            points, self.cluster_gap_m, self.min_cluster_points
        )
        candidates = [cluster_to_candidate(cluster) for cluster in clusters]
        self._publish_debug_markers(msg, candidates)
        visible_tracks = self._update_tracks(candidates, stamp_s)
        self._publish_candidates(msg, visible_tracks)
        primary_track = self._select_primary_track(visible_tracks)
        if primary_track is None:
            return

        self.primary_track_id = primary_track.track_id
        self._publish_track(msg, primary_track)
        self._publish_state("TRACKING")

    def _cloud_cb(self, msg: PointCloud2) -> None:
        stamp_s = Time.from_msg(msg.header.stamp).nanoseconds / 1e9
        points = decode_xyz_points(msg)
        points = filter_cloud_points(
            points,
            min_range_m=self.pointcloud_min_range_m,
            max_range_m=self.pointcloud_max_range_m,
            min_z_m=self.pointcloud_min_z_m,
            max_z_m=self.pointcloud_max_z_m,
        )
        points = downsample_cloud_points(
            points, voxel_size_m=self.pointcloud_voxel_size_m
        )
        points = self._transform_cloud_points_to_output_frame(points, msg)
        if not points:
            self._publish_state("SEARCHING")
            return

        clusters = cluster_cloud_points(
            points,
            cluster_gap_m=self.cluster_gap_m,
            min_cluster_points=self.pointcloud_min_cluster_points,
        )
        candidates = [cloud_cluster_to_candidate(cluster) for cluster in clusters]
        self._publish_debug_markers(msg.header, candidates)
        visible_tracks = self._update_tracks(candidates, stamp_s)
        self._publish_candidates(msg.header, visible_tracks)
        primary_track = self._select_primary_track(visible_tracks)
        if primary_track is None:
            return

        self.primary_track_id = primary_track.track_id
        self._publish_track(msg.header, primary_track)
        self._publish_state("TRACKING")

    def _transform_cloud_points_to_output_frame(
        self, points: list[CloudPoint], msg: PointCloud2
    ) -> list[CloudPoint]:
        source_frame = resolve_cloud_source_frame(
            msg.header.frame_id, self.cloud_frame_override
        )
        if not source_frame or source_frame == self.output_frame:
            return points

        try:
            transform = self.tf_buffer.lookup_transform(
                self.output_frame,
                source_frame,
                Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=0.2),
            )
        except TransformException as exc:
            now_s = self.get_clock().now().nanoseconds / 1e9
            if now_s - self._last_tf_warning_s > 2.0:
                self._last_tf_warning_s = now_s
                self.get_logger().warning(
                    f"PointCloud transform unavailable {source_frame} -> {self.output_frame}: {exc}"
                )
            return []

        return [transform_cloud_point(point, transform) for point in points]

    def _update_tracks(
        self, candidates: list[ClusterCandidate], stamp_s: float
    ) -> list[ActiveTrack]:
        unmatched_candidates = list(candidates)
        matches: list[TrackMatch] = []
        matched_track_ids: set[int] = set()

        for track in sorted(self.active_tracks, key=lambda item: item.last_time_s, reverse=True):
            candidate = choose_matched_candidate(
                unmatched_candidates,
                (track.x, track.y),
                self.match_distance_m,
            )
            if candidate is None:
                continue
            matches.append(TrackMatch(track=track, candidate=candidate))
            matched_track_ids.add(track.track_id)
            unmatched_candidates.remove(candidate)

        updated_tracks: list[ActiveTrack] = []
        visible_tracks: list[ActiveTrack] = []

        for match in matches:
            updated_track = self._updated_track(match.track, match.candidate, stamp_s)
            updated_tracks.append(updated_track)
            visible_tracks.append(updated_track)

        for candidate in unmatched_candidates:
            new_track = ActiveTrack(
                track_id=self.next_track_id,
                x=candidate.centroid_x,
                y=candidate.centroid_y,
                velocity_x=0.0,
                velocity_y=0.0,
                last_time_s=stamp_s,
            )
            self.next_track_id += 1
            updated_tracks.append(new_track)
            visible_tracks.append(new_track)

        for track in self.active_tracks:
            if track.track_id in matched_track_ids:
                continue
            if stamp_s - track.last_time_s <= self.lost_timeout_s:
                updated_tracks.append(track)

        self.active_tracks = sorted(updated_tracks, key=lambda item: item.track_id)
        return sorted(visible_tracks, key=lambda item: item.track_id)

    def _updated_track(
        self, track: ActiveTrack, candidate: ClusterCandidate, stamp_s: float
    ) -> ActiveTrack:
        dt = max(1e-3, stamp_s - track.last_time_s)
        raw_velocity = (
            (candidate.centroid_x - track.x) / dt,
            (candidate.centroid_y - track.y) / dt,
        )
        alpha = compute_ema_alpha(dt, self.velocity_filter_tau_s)
        filtered_velocity = blend_velocity(
            (track.velocity_x, track.velocity_y),
            raw_velocity,
            alpha,
        )
        return ActiveTrack(
            track_id=track.track_id,
            x=candidate.centroid_x,
            y=candidate.centroid_y,
            velocity_x=filtered_velocity[0],
            velocity_y=filtered_velocity[1],
            last_time_s=stamp_s,
        )

    def _select_primary_track(
        self, visible_tracks: list[ActiveTrack]
    ) -> ActiveTrack | None:
        if not visible_tracks:
            return None
        if self.primary_track_id is not None:
            for track in visible_tracks:
                if track.track_id == self.primary_track_id:
                    return track

        candidates = [
            ClusterCandidate(
                centroid_x=track.x,
                centroid_y=track.y,
                min_range_m=(track.x**2 + track.y**2) ** 0.5,
                bearing_rad=math.atan2(track.y, track.x),
                num_points=1,
            )
            for track in visible_tracks
        ]
        primary_candidate = choose_initial_candidate(
            candidates, self.initial_max_abs_bearing_rad, self.min_track_range_m
        )
        if primary_candidate is None:
            return None
        for track in visible_tracks:
            if (
                abs(track.x - primary_candidate.centroid_x) < 1e-6
                and abs(track.y - primary_candidate.centroid_y) < 1e-6
            ):
                return track
        return None

    def _publish_track(self, header, track: ActiveTrack) -> None:
        pose = PoseStamped()
        pose.header = header
        pose.header.frame_id = self.output_frame
        pose.pose.position.x = float(track.x)
        pose.pose.position.y = float(track.y)
        pose.pose.orientation.w = 1.0
        self.track_pose_pub.publish(pose)

        twist = TwistStamped()
        twist.header = pose.header
        twist.twist.linear.x = float(track.velocity_x)
        twist.twist.linear.y = float(track.velocity_y)
        self.track_twist_pub.publish(twist)
        self.track_id_pub.publish(Int32(data=int(track.track_id)))

    def _publish_candidates(self, header, visible_tracks: list[ActiveTrack]) -> None:
        poses = PoseArray()
        poses.header = header
        poses.header.frame_id = self.output_frame
        ids = Int32MultiArray()
        velocities = Float32MultiArray()

        for track in visible_tracks:
            pose = Pose()
            pose.position.x = float(track.x)
            pose.position.y = float(track.y)
            pose.orientation.w = 1.0
            poses.poses.append(pose)
            ids.data.append(int(track.track_id))
            velocities.data.extend(
                [float(track.velocity_x), float(track.velocity_y)]
            )

        self.candidate_poses_pub.publish(poses)
        self.candidate_ids_pub.publish(ids)
        self.candidate_velocities_pub.publish(velocities)

    def _publish_debug_markers(self, header, candidates: list[ClusterCandidate]) -> None:
        markers = MarkerArray()
        for idx, candidate in enumerate(candidates):
            marker = Marker()
            marker.header = header
            marker.header.frame_id = self.output_frame
            marker.ns = "lidar_tracks"
            marker.id = idx
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(candidate.centroid_x)
            marker.pose.position.y = float(candidate.centroid_y)
            marker.pose.position.z = 0.15
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.12
            marker.scale.y = 0.12
            marker.scale.z = 0.12
            marker.color.a = 0.85
            marker.color.r = 0.1
            marker.color.g = 0.8
            marker.color.b = 0.2
            markers.markers.append(marker)
        self.track_markers_pub.publish(markers)

    def _stale_check_cb(self) -> None:
        if not self.active_tracks:
            return
        now_s = self.get_clock().now().nanoseconds / 1e9
        self.active_tracks = [
            track
            for track in self.active_tracks
            if now_s - track.last_time_s <= self.lost_timeout_s
        ]
        if (
            self.primary_track_id is not None
            and all(track.track_id != self.primary_track_id for track in self.active_tracks)
        ):
            self.primary_track_id = None
        if not self.active_tracks:
            self._publish_state("LOST")

    def _publish_state(self, state: str) -> None:
        self.last_state = state
        self.track_state_pub.publish(String(data=state))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarTrackDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
