"""Navigation-facing adapter for the stable follow-goal boundary."""

from copy import deepcopy

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

DEFAULT_FOLLOW_GOAL_TOPIC = "/follow/follow_goal"
DEFAULT_NAV_GOAL_TOPIC = "/follow/nav_goal"


def nav_goal_output_topic() -> str:
    return DEFAULT_NAV_GOAL_TOPIC


def adapt_follow_goal(msg: PoseStamped) -> PoseStamped:
    return deepcopy(msg)


class NavGoalAdapter(Node):
    """Republish follow goals onto a nav-facing boundary topic."""

    def __init__(self) -> None:
        super().__init__("nav_goal_adapter")

        self.declare_parameter("follow_goal_topic", DEFAULT_FOLLOW_GOAL_TOPIC)
        self.declare_parameter("nav_goal_topic", DEFAULT_NAV_GOAL_TOPIC)

        self.follow_goal_topic = str(self.get_parameter("follow_goal_topic").value)
        self.nav_goal_topic = str(self.get_parameter("nav_goal_topic").value)

        self.nav_goal_pub = self.create_publisher(PoseStamped, self.nav_goal_topic, 10)
        self.create_subscription(PoseStamped, self.follow_goal_topic, self._goal_cb, 10)

        self.get_logger().info(
            f"Nav goal adapter ready follow_goal={self.follow_goal_topic} nav_goal={self.nav_goal_topic}"
        )

    def _goal_cb(self, msg: PoseStamped) -> None:
        self.nav_goal_pub.publish(adapt_follow_goal(msg))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NavGoalAdapter()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
