"""Simulation-first camera-only target detector for Follow-Me Phase 1.

This node reuses the proven detection approach from the existing sim package
but publishes the repo-root /follow interfaces so the implementation can grow
cleanly toward the real robot integration later.
"""

from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, RegionOfInterest
from std_msgs.msg import Float32, Header, String

from follow_me_perception.geometry import (
    bearing_from_normalized_x,
    normalized_bbox_center,
    planar_pose_from_range_bearing,
    range_from_bbox_height,
)
from follow_me_perception.target_filter import (
    blend_velocity,
    blend_xy,
    compute_ema_alpha,
    should_reject_measurement,
)

try:
    import cv2
    from cv_bridge import CvBridge

    CV_OK = True
except ImportError:
    CV_OK = False


class CameraTargetDetector(Node):
    """Detect a person in RGB images and publish a target pose in base frame."""

    def __init__(self) -> None:
        super().__init__("camera_target_detector")

        self.declare_parameter("mode", "yolo")
        self.declare_parameter("yolo_model", "yolov8n.pt")
        self.declare_parameter("confidence", 0.45)
        self.declare_parameter("camera_hfov", 1.3962634)
        self.declare_parameter("person_height", 1.55)
        self.declare_parameter("image_topic", "/camera")
        self.declare_parameter("scan_topic", "")
        self.declare_parameter("output_frame", "base_link")
        self.declare_parameter("position_filter_tau_s", 0.35)
        self.declare_parameter("velocity_filter_tau_s", 0.45)
        self.declare_parameter("max_target_jump_m", 0.9)
        self.declare_parameter("max_target_speed_mps", 2.5)
        self.declare_parameter("hold_last_target_s", 0.35)
        self.declare_parameter("lost_timeout_s", 0.75)

        self.mode = str(self.get_parameter("mode").value)
        self.conf_thresh = float(self.get_parameter("confidence").value)
        self.camera_hfov = float(self.get_parameter("camera_hfov").value)
        self.person_height = float(self.get_parameter("person_height").value)
        self.output_frame = str(self.get_parameter("output_frame").value)
        self.position_filter_tau_s = float(
            self.get_parameter("position_filter_tau_s").value
        )
        self.velocity_filter_tau_s = float(
            self.get_parameter("velocity_filter_tau_s").value
        )
        self.max_target_jump_m = float(self.get_parameter("max_target_jump_m").value)
        self.max_target_speed_mps = float(
            self.get_parameter("max_target_speed_mps").value
        )
        self.hold_last_target_s = float(self.get_parameter("hold_last_target_s").value)
        self.lost_timeout_s = float(self.get_parameter("lost_timeout_s").value)

        self.status_pub = self.create_publisher(String, "/follow/status", 10)
        self.camera_target_pose_pub = self.create_publisher(
            PoseStamped, "/follow/camera/target_pose", 10
        )
        self.camera_target_twist_pub = self.create_publisher(
            TwistStamped, "/follow/camera/target_twist", 10
        )
        self.camera_bearing_pub = self.create_publisher(
            Float32, "/follow/camera/bearing", 10
        )
        self.camera_confidence_pub = self.create_publisher(
            Float32, "/follow/camera/confidence", 10
        )
        self.camera_lock_pub = self.create_publisher(
            String, "/follow/camera/lock_state", 10
        )
        self.camera_roi_pub = self.create_publisher(
            RegionOfInterest, "/follow/camera/roi", 10
        )
        self.debug_state_pub = self.create_publisher(String, "/follow/debug/state", 10)
        self.debug_raw_pose_pub = self.create_publisher(
            PoseStamped, "/follow/debug/raw_target_pose", 10
        )
        self.debug_filtered_pose_pub = self.create_publisher(
            PoseStamped, "/follow/debug/filtered_target_pose", 10
        )
        self.debug_raw_twist_pub = self.create_publisher(
            TwistStamped, "/follow/debug/raw_target_twist", 10
        )
        self.debug_filtered_twist_pub = self.create_publisher(
            TwistStamped, "/follow/debug/filtered_target_twist", 10
        )

        self.status = ""
        self.filtered_pose_xy: Optional[Tuple[float, float]] = None
        self.filtered_velocity_xy: Tuple[float, float] = (0.0, 0.0)
        self.last_measurement_time: Optional[float] = None
        self.last_publish_clock_time: Optional[Time] = None
        self.last_debug_state = ""

        if not CV_OK:
            self.get_logger().fatal("cv_bridge / OpenCV not found; detector cannot run")
            raise RuntimeError("Missing cv_bridge/OpenCV")
        self.bridge = CvBridge()

        self.yolo_model = None
        if self.mode == "yolo":
            model_name = str(self.get_parameter("yolo_model").value)
            self.yolo_model = self._try_load_yolo_model(model_name)
            if self.yolo_model is None:
                self.get_logger().warn(
                    "ultralytics is unavailable; falling back to color mode for simulation"
                )
                self.mode = "color"

        if self.mode == "color":
            self.get_logger().info("Running in color detection mode")

        image_topic = str(self.get_parameter("image_topic").value)
        self.create_subscription(Image, image_topic, self._image_cb, 5)
        self.create_timer(0.1, self._stale_check_cb)

        self._publish_status("SEARCHING")
        self._publish_debug_state("SEARCHING")
        self.camera_lock_pub.publish(String(data="SEARCHING"))
        self.get_logger().info(
            f"Detector ready [mode={self.mode}] image={image_topic} frame={self.output_frame}"
        )

    def _image_cb(self, msg: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        if self.mode == "yolo":
            detection = self._detect_yolo(frame)
        else:
            detection = self._detect_color(frame)

        if detection is None:
            self._handle_missing_detection(msg)
            return

        x1, y1, x2, y2, conf = detection
        self._publish_target(msg, frame, x1, y1, x2, y2, conf)

    def _detect_yolo(self, frame: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
        assert self.yolo_model is not None

        results = self.yolo_model(frame, verbose=False, conf=self.conf_thresh)
        best = None
        best_area = 0.0

        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) != 0:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                area = float((x2 - x1) * (y2 - y1))
                if area > best_area:
                    best_area = area
                    best = (float(x1), float(y1), float(x2), float(y2), float(box.conf[0]))

        return best

    def _detect_color(
        self, frame: np.ndarray
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Fallback for the current sim human model when YOLO is unreliable."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # The current sim actor is rendered with saturated clothing and skin
        # tones against a low-saturation grey background.
        mask = cv2.inRange(hsv, np.array([0, 35, 25]), np.array([179, 255, 255]))
        bright_neutral = cv2.inRange(
            hsv, np.array([0, 0, 180]), np.array([179, 34, 255])
        )
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(bright_neutral))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 1200:
            return None

        x, y, w, h = cv2.boundingRect(largest)
        return (
            float(x),
            float(y),
            float(x + w),
            float(y + h),
            0.85,
        )

    def _publish_target(
        self,
        msg: Image,
        frame: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        conf: float,
    ) -> None:
        height, width = frame.shape[:2]
        bbox_h = y2 - y1

        norm_x = normalized_bbox_center(width, x1, x2)
        dist_bbox = range_from_bbox_height(
            bbox_height=bbox_h,
            image_width=width,
            camera_hfov=self.camera_hfov,
            person_height=self.person_height,
        )

        bearing = bearing_from_normalized_x(norm_x, self.camera_hfov)
        self._publish_camera_observation(
            bearing=bearing,
            conf=conf,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )
        raw_xy = planar_pose_from_range_bearing(dist_bbox, bearing)
        measurement_time = self._stamp_to_sec(msg.header.stamp)
        self._publish_pose(self.debug_raw_pose_pub, msg.header, raw_xy)

        raw_velocity_xy = (0.0, 0.0)
        if self.filtered_pose_xy is not None and self.last_measurement_time is not None:
            dt = measurement_time - self.last_measurement_time
            if should_reject_measurement(
                self.filtered_pose_xy,
                raw_xy,
                dt,
                self.max_target_jump_m,
                self.max_target_speed_mps,
            ):
                self._publish_debug_state("HOLDING")
                self._republish_filtered_target(msg.header)
                return
            if dt > 1e-3:
                raw_velocity_xy = (
                    (raw_xy[0] - self.filtered_pose_xy[0]) / dt,
                    (raw_xy[1] - self.filtered_pose_xy[1]) / dt,
                )

        filtered_xy = raw_xy
        if self.filtered_pose_xy is not None and self.last_measurement_time is not None:
            pos_alpha = compute_ema_alpha(
                measurement_time - self.last_measurement_time, self.position_filter_tau_s
            )
            filtered_xy = blend_xy(self.filtered_pose_xy, raw_xy, pos_alpha)

        if self.last_measurement_time is not None:
            vel_alpha = compute_ema_alpha(
                measurement_time - self.last_measurement_time, self.velocity_filter_tau_s
            )
            self.filtered_velocity_xy = blend_velocity(
                self.filtered_velocity_xy, raw_velocity_xy, vel_alpha
            )
        else:
            self.filtered_velocity_xy = (0.0, 0.0)

        self.filtered_pose_xy = filtered_xy
        self.last_measurement_time = measurement_time
        self._publish_pose(self.camera_target_pose_pub, msg.header, filtered_xy)
        self._publish_pose(self.debug_filtered_pose_pub, msg.header, filtered_xy)
        self._publish_twist(self.debug_raw_twist_pub, msg.header, raw_velocity_xy)
        self._publish_twist(
            self.camera_target_twist_pub, msg.header, self.filtered_velocity_xy
        )
        self._publish_twist(
            self.debug_filtered_twist_pub, msg.header, self.filtered_velocity_xy
        )
        self.last_publish_clock_time = self.get_clock().now()
        self._publish_status("FOLLOWING")
        self._publish_debug_state("FOLLOWING")
        self.camera_lock_pub.publish(String(data="LOCKED"))
        self.get_logger().debug(
            f"Target pose raw=({raw_xy[0]:.2f}, {raw_xy[1]:.2f}) "
            f"filtered=({filtered_xy[0]:.2f}, {filtered_xy[1]:.2f}) "
            f"conf={conf:.2f} norm_x={norm_x:.2f}"
        )

    def _try_load_yolo_model(self, model_name: str):
        try:
            from ultralytics import YOLO
        except ImportError:
            return None

        self.get_logger().info(f"Loading YOLO model: {model_name}")
        model = YOLO(model_name)
        self.get_logger().info("YOLO model loaded")
        return model

    def _handle_missing_detection(self, msg: Image) -> None:
        if (
            self.filtered_pose_xy is not None
            and self.last_measurement_time is not None
            and self._stamp_to_sec(msg.header.stamp) - self.last_measurement_time
            <= self.hold_last_target_s
        ):
            self._publish_debug_state("HOLDING")
            self.camera_lock_pub.publish(String(data="HOLDING"))
            self._republish_filtered_target(msg.header)
            return
        self._mark_target_lost()

    def _stale_check_cb(self) -> None:
        if self.filtered_pose_xy is None or self.last_publish_clock_time is None:
            return
        age_s = (self.get_clock().now() - self.last_publish_clock_time).nanoseconds / 1e9
        if age_s > self.lost_timeout_s:
            self._mark_target_lost()

    def _republish_filtered_target(self, header) -> None:
        if self.filtered_pose_xy is None:
            self._mark_target_lost()
            return
        self._publish_pose(self.camera_target_pose_pub, header, self.filtered_pose_xy)
        self._publish_pose(self.debug_filtered_pose_pub, header, self.filtered_pose_xy)
        self._publish_twist(
            self.camera_target_twist_pub, header, self.filtered_velocity_xy
        )
        self._publish_twist(
            self.debug_filtered_twist_pub, header, self.filtered_velocity_xy
        )
        self.last_publish_clock_time = self.get_clock().now()
        self._publish_status("FOLLOWING")

    def _mark_target_lost(self) -> None:
        self.filtered_velocity_xy = (0.0, 0.0)
        self.last_publish_clock_time = None
        self._publish_status("LOST")
        self._publish_debug_state("LOST")
        self.camera_lock_pub.publish(String(data="LOST"))
        zero_header = self._clock_header()
        self._publish_twist(self.camera_target_twist_pub, zero_header, (0.0, 0.0))
        self._publish_twist(self.debug_filtered_twist_pub, zero_header, (0.0, 0.0))

    def _publish_camera_observation(
        self,
        bearing: float,
        conf: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> None:
        self.camera_bearing_pub.publish(Float32(data=float(bearing)))
        self.camera_confidence_pub.publish(Float32(data=float(conf)))
        roi = RegionOfInterest()
        roi.x_offset = max(0, int(round(x1)))
        roi.y_offset = max(0, int(round(y1)))
        roi.width = max(0, int(round(x2 - x1)))
        roi.height = max(0, int(round(y2 - y1)))
        self.camera_roi_pub.publish(roi)

    def _publish_pose(self, publisher, header, xy: Tuple[float, float]) -> None:
        pose = PoseStamped()
        pose.header = header
        pose.header.frame_id = self.output_frame
        pose.pose.position.x = float(xy[0])
        pose.pose.position.y = float(xy[1])
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        publisher.publish(pose)

    def _publish_twist(self, publisher, header, vel_xy: Tuple[float, float]) -> None:
        twist = TwistStamped()
        twist.header = header
        twist.header.frame_id = self.output_frame
        twist.twist.linear.x = float(vel_xy[0])
        twist.twist.linear.y = float(vel_xy[1])
        publisher.publish(twist)

    def _publish_debug_state(self, state: str) -> None:
        if state == self.last_debug_state:
            return
        self.last_debug_state = state
        self.debug_state_pub.publish(String(data=state))

    def _clock_header(self):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.output_frame
        return header

    def _stamp_to_sec(self, stamp) -> float:
        return Time.from_msg(stamp).nanoseconds / 1e9

    def _publish_status(self, status: str) -> None:
        if status == self.status:
            return
        self.status = status
        self.status_pub.publish(String(data=status))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraTargetDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
