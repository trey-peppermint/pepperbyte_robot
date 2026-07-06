from geometry_msgs.msg import PoseStamped

from follow_me_perception.nav_goal_adapter import (
    DEFAULT_FOLLOW_GOAL_TOPIC,
    DEFAULT_NAV_GOAL_TOPIC,
    adapt_follow_goal,
    nav_goal_output_topic,
)


def test_nav_goal_output_topic_matches_stable_nav_boundary():
    assert DEFAULT_FOLLOW_GOAL_TOPIC == "/follow/follow_goal"
    assert DEFAULT_NAV_GOAL_TOPIC == "/follow/nav_goal"
    assert nav_goal_output_topic() == "/follow/nav_goal"


def test_adapt_follow_goal_preserves_pose_content():
    msg = PoseStamped()
    msg.header.frame_id = "base_footprint"
    msg.pose.position.x = 1.25
    msg.pose.position.y = -0.4
    msg.pose.orientation.w = 1.0

    adapted = adapt_follow_goal(msg)

    assert adapted is not msg
    assert adapted.header.frame_id == "base_footprint"
    assert adapted.pose.position.x == 1.25
    assert adapted.pose.position.y == -0.4
    assert adapted.pose.orientation.w == 1.0
