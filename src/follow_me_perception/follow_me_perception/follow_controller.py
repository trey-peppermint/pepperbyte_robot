"""Leader-follower controller for the follow-me simulation."""

from typing import Optional, Tuple

import math

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))


def norm_xy(x: float, y: float) -> float:
    return math.hypot(x, y)


class FollowController(Node):
    """Project a follow goal and generate smooth cmd_vel from target pose."""

    def __init__(self) -> None:
        super().__init__("follow_controller")

        self.declare_parameter("target_pose_topic", "/follow/target_pose")
        self.declare_parameter("target_twist_topic", "/follow/target_twist")
        self.declare_parameter("follow_goal_topic", "/follow/follow_goal")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("follow_distance_m", 1.2)
        self.declare_parameter("distance_deadband_m", 0.15)
        self.declare_parameter("target_prediction_horizon_s", 0.35)
        self.declare_parameter("lost_timeout_s", 0.8)
        self.declare_parameter("hard_stop_distance_m", 0.65)
        self.declare_parameter("safety_slowdown_distance_m", 1.0)
        self.declare_parameter("heading_slowdown_start_rad", 0.35)
        self.declare_parameter("heading_stop_rad", 0.9)
        self.declare_parameter("max_linear_speed_mps", 0.75)
        self.declare_parameter("max_angular_speed_rps", 1.4)
        self.declare_parameter("max_linear_accel_mps2", 0.9)
        self.declare_parameter("max_angular_accel_rps2", 2.0)
        self.declare_parameter("linear_kp", 0.9)
        self.declare_parameter("angular_kp", 1.8)

        self.target_pose_topic = str(self.get_parameter("target_pose_topic").value)
        self.target_twist_topic = str(self.get_parameter("target_twist_topic").value)
        self.follow_goal_topic = str(self.get_parameter("follow_goal_topic").value)
        self.cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.follow_distance_m = float(self.get_parameter("follow_distance_m").value)
        self.distance_deadband_m = float(self.get_parameter("distance_deadband_m").value)
        self.target_prediction_horizon_s = float(
            self.get_parameter("target_prediction_horizon_s").value
        )
        self.lost_timeout_s = float(self.get_parameter("lost_timeout_s").value)
        self.hard_stop_distance_m = float(
            self.get_parameter("hard_stop_distance_m").value
        )
        self.safety_slowdown_distance_m = float(
            self.get_parameter("safety_slowdown_distance_m").value
        )
        self.heading_slowdown_start_rad = float(
            self.get_parameter("heading_slowdown_start_rad").value
        )
        self.heading_stop_rad = float(self.get_parameter("heading_stop_rad").value)
        self.max_linear_speed_mps = float(
            self.get_parameter("max_linear_speed_mps").value
        )
        self.max_angular_speed_rps = float(
            self.get_parameter("max_angular_speed_rps").value
        )
        self.max_linear_accel_mps2 = float(
            self.get_parameter("max_linear_accel_mps2").value
        )
        self.max_angular_accel_rps2 = float(
            self.get_parameter("max_angular_accel_rps2").value
        )
        self.linear_kp = float(self.get_parameter("linear_kp").value)
        self.angular_kp = float(self.get_parameter("angular_kp").value)

        self.follow_goal_pub = self.create_publisher(
            PoseStamped, self.follow_goal_topic, 10
        )
        self.cmd_vel_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.debug_state_pub = self.create_publisher(String, "/follow/debug/controller_state", 10)
        self.debug_raw_cmd_pub = self.create_publisher(Twist, "/follow/debug/raw_cmd_vel", 10)
        self.debug_limited_cmd_pub = self.create_publisher(
            Twist, "/follow/debug/limited_cmd_vel", 10
        )

        self.create_subscription(PoseStamped, self.target_pose_topic, self._target_pose_cb, 10)
        self.create_subscription(TwistStamped, self.target_twist_topic, self._target_twist_cb, 10)

        self.latest_target_pose: Optional[PoseStamped] = None
        self.latest_target_vel_xy: Tuple[float, float] = (0.0, 0.0)
        self.last_target_time: Optional[Time] = None
        self.last_control_time: Optional[Time] = None
        self.last_cmd = Twist()
        self.last_state = ""

        control_period = 1.0 / max(self.control_rate_hz, 1e-3)
        self.create_timer(control_period, self._control_cb)
        self._publish_state("SEARCHING")

    def _target_pose_cb(self, msg: PoseStamped) -> None:
        self.latest_target_pose = msg
        self.last_target_time = self.get_clock().now()

    def _target_twist_cb(self, msg: TwistStamped) -> None:
        self.latest_target_vel_xy = (msg.twist.linear.x, msg.twist.linear.y)

    def _control_cb(self) -> None:
        now = self.get_clock().now()
        dt = 1.0 / self.control_rate_hz
        if self.last_control_time is not None:
            dt = max(1e-3, (now - self.last_control_time).nanoseconds / 1e9)
        self.last_control_time = now

        if self.latest_target_pose is None or self.last_target_time is None:
            self._stop("SEARCHING", dt)
            return

        age_s = (now - self.last_target_time).nanoseconds / 1e9
        if age_s > self.lost_timeout_s:
            self._stop("LOST", dt)
            return

        target_x = self.latest_target_pose.pose.position.x
        target_y = self.latest_target_pose.pose.position.y
        pred_x = target_x + self.latest_target_vel_xy[0] * self.target_prediction_horizon_s
        pred_y = target_y + self.latest_target_vel_xy[1] * self.target_prediction_horizon_s

        target_range = norm_xy(pred_x, pred_y)
        if target_range < 1e-6:
            self._stop("SEARCHING", dt)
            return

        unit_x = pred_x / target_range
        unit_y = pred_y / target_range
        goal_x = pred_x - unit_x * self.follow_distance_m
        goal_y = pred_y - unit_y * self.follow_distance_m

        goal = PoseStamped()
        goal.header = self.latest_target_pose.header
        goal.pose.position.x = float(goal_x)
        goal.pose.position.y = float(goal_y)
        goal.pose.orientation.w = 1.0
        self.follow_goal_pub.publish(goal)

        distance_error = target_range - self.follow_distance_m
        heading_error = math.atan2(pred_y, pred_x)

        raw_cmd = Twist()
        raw_cmd.angular.z = clamp(
            self.angular_kp * heading_error,
            -self.max_angular_speed_rps,
            self.max_angular_speed_rps,
        )

        if target_range <= self.hard_stop_distance_m:
            desired_linear = 0.0
            state = "HARD_STOP"
        elif abs(distance_error) <= self.distance_deadband_m:
            desired_linear = 0.0
            state = "HOLD_DISTANCE"
        else:
            desired_linear = clamp(
                self.linear_kp * max(0.0, distance_error),
                0.0,
                self.max_linear_speed_mps,
            )
            state = "FOLLOWING"

        abs_heading = abs(heading_error)
        if abs_heading >= self.heading_stop_rad:
            desired_linear = 0.0
            if state == "FOLLOWING":
                state = "TURN_IN_PLACE"
        elif abs_heading > self.heading_slowdown_start_rad:
            span = self.heading_stop_rad - self.heading_slowdown_start_rad
            if span > 1e-6:
                scale = 1.0 - (
                    (abs_heading - self.heading_slowdown_start_rad) / span
                )
                desired_linear *= clamp(scale, 0.0, 1.0)

        if target_range < self.safety_slowdown_distance_m:
            slowdown_span = max(
                1e-3, self.safety_slowdown_distance_m - self.hard_stop_distance_m
            )
            safety_scale = (
                target_range - self.hard_stop_distance_m
            ) / slowdown_span
            desired_linear *= clamp(safety_scale, 0.0, 1.0)
            if state == "FOLLOWING":
                state = "SAFETY_SLOW"

        raw_cmd.linear.x = desired_linear
        self.debug_raw_cmd_pub.publish(raw_cmd)

        limited = Twist()
        limited.linear.x = self._limit_rate(
            self.last_cmd.linear.x,
            raw_cmd.linear.x,
            self.max_linear_accel_mps2,
            dt,
        )
        limited.angular.z = self._limit_rate(
            self.last_cmd.angular.z,
            raw_cmd.angular.z,
            self.max_angular_accel_rps2,
            dt,
        )

        self.cmd_vel_pub.publish(limited)
        self.debug_limited_cmd_pub.publish(limited)
        self.last_cmd = limited
        self._publish_state(state)

    def _stop(self, state: str, dt: float) -> None:
        stop_cmd = Twist()
        limited = Twist()
        limited.linear.x = self._limit_rate(
            self.last_cmd.linear.x, 0.0, self.max_linear_accel_mps2, dt
        )
        limited.angular.z = self._limit_rate(
            self.last_cmd.angular.z, 0.0, self.max_angular_accel_rps2, dt
        )
        self.debug_raw_cmd_pub.publish(stop_cmd)
        self.debug_limited_cmd_pub.publish(limited)
        self.cmd_vel_pub.publish(limited)
        self.last_cmd = limited
        self._publish_state(state)

    def _publish_state(self, state: str) -> None:
        if state == self.last_state:
            return
        self.last_state = state
        self.debug_state_pub.publish(String(data=state))

    def _limit_rate(
        self, previous: float, desired: float, max_accel: float, dt: float
    ) -> float:
        max_step = max_accel * dt
        return clamp(desired, previous - max_step, previous + max_step)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FollowController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
