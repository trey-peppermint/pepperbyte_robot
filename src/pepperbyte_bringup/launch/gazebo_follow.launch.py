# Copyright (c) 2026 Peppermint Robotics. All rights reserved.
#
# Gazebo Harmonic (gz-sim8) simulation — PERSON FOLLOWING on PepperByte.
#
# Ported from Ignition Fortress to Gazebo Harmonic / ROS 2 Jazzy (ros_gz) to
# match this workstation. Mirrors the proven Follow-Me sim patterns:
#   - ros_gz_sim / ros_gz_bridge with gz.msgs.*
#   - LiDAR consumed as a PointCloud2 with cloud_frame_override=lidar_link
#     (avoids Gazebo's scoped sensor frame names)
#
# Pipeline / topic flow:
#   /camera      (gz RGB cam)   → [bridge] → camera_target_detector → /follow/camera/*
#   /scan/points (gz gpu_lidar) → [bridge] → lidar_track_detector   → /follow/lidar/*
#                       camera + lidar → target_fusion → /follow/target_pose
#                       → follow_controller → /cmd_vel → [bridge] → gz DiffDrive
#
# NOTE: twist_mux is not installed on Jazzy, so the follow controller publishes
# directly to /cmd_vel here. On the real robot (Humble) it publishes follow_vel
# through twist_mux (see config/twist_mux.yaml) so the joystick can override.
#
# No SLAM/EKF/Nav2 needed: the follow pipeline works in the base_footprint frame,
# whose TF comes from robot_state_publisher.
#
# Run:  ros2 launch pepperbyte_bringup gazebo_follow.launch.py
#   detector_mode:=yolo|color   (default yolo; color is tuned for the sim actor)
#   headless:=true              (no Gazebo GUI)

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    detector_mode = LaunchConfiguration('detector_mode')
    headless = LaunchConfiguration('headless')
    person_x = LaunchConfiguration('person_x')
    person_y = LaunchConfiguration('person_y')
    follow = LaunchConfiguration('follow')

    desc_share = get_package_share_directory('pepperbyte_description')
    fmp_share  = get_package_share_directory('follow_me_perception')

    xacro_file   = os.path.join(desc_share, 'urdf', 'pepperbyte.urdf.xacro')
    world        = LaunchConfiguration('world')
    world_path   = PathJoinSubstitution([desc_share, 'worlds', world])
    human_sdf    = os.path.join(desc_share, 'models', 'human_static', 'model.sdf')
    robot_sdf    = os.path.join(desc_share, 'models', 'pepperbyte_sim', 'model.sdf')
    yolo_weights = os.path.join(fmp_share, 'yolov8n.pt')

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]),
        value_type=str,
    )

    gz_launch = os.path.join(
        get_package_share_directory('ros_gz_sim'),
        'launch', 'gz_sim.launch.py'
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('world', default_value='commercial_building.sdf',
                              description='World SDF filename under pepperbyte_description/worlds'),
        DeclareLaunchArgument(
            'detector_mode', default_value='yolo',
            description='Person detector: "yolo" (real, needs ultralytics) or '
                        '"color" (HSV blob tuned for the sim actor)'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='Run Gazebo without the GUI'),
        DeclareLaunchArgument('person_x', default_value='1.7',
                              description='Person spawn X (m, in front of robot)'),
        DeclareLaunchArgument('person_y', default_value='0.0'),
        DeclareLaunchArgument('follow', default_value='true',
                              description='Run the follow nodes (false = just spawn robot+person, no autonomy)'),

        # --- Gazebo Harmonic: open follow world (has gz-sim-sensors ogre2) ---
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch),
            launch_arguments={'gz_args': [TextSubstitution(text='-r '), world_path]}.items(),
            condition=UnlessCondition(headless),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch),
            launch_arguments={'gz_args': [TextSubstitution(text='-s -r '), world_path]}.items(),
            condition=IfCondition(headless),
        ),

        # --- robot_state_publisher (URDF TF tree, rooted at base_footprint) ---
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description,
                'use_sim_time': use_sim_time,
            }],
        ),

        # --- ROS <-> gz bridge ---
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='gz_bridge',
            output='screen',
            arguments=[
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                '/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
                '/camera@sensor_msgs/msg/Image[gz.msgs.Image',
                '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            ],
        ),

        # --- Robot is baked into commercial_building.sdf for this test, so it
        #     loads with the world (no dynamic spawn). ---

        # --- Spawn the stationary person ~1.7 m in front of the robot ---
        TimerAction(
            period=3.0,
            actions=[Node(
                package='ros_gz_sim',
                executable='create',
                name='spawn_person',
                output='screen',
                arguments=[
                    '-name', 'human',
                    '-file', human_sdf,
                    '-x', person_x, '-y', person_y, '-z', '0.0',
                ],
            )],
        ),

        # --- Follow pipeline (staggered so the bridge/topics come up first) ---
        TimerAction(
            period=5.5,
            actions=[Node(
                package='follow_me_perception',
                executable='lidar_track_detector',
                name='lidar_track_detector',
                output='screen',
                condition=IfCondition(follow),
                parameters=[{
                    'lidar_input_mode': 'pointcloud',
                    'cloud_topic': '/scan/points',
                    'cloud_frame_override': 'lidar_link',
                    'output_frame': 'base_footprint',
                    'use_sim_time': use_sim_time,
                }],
            )],
        ),
        TimerAction(
            period=6.0,
            actions=[Node(
                package='follow_me_perception',
                executable='camera_target_detector',
                name='camera_target_detector',
                output='screen',
                condition=IfCondition(follow),
                parameters=[{
                    'mode': detector_mode,
                    'yolo_model': yolo_weights,
                    'image_topic': '/camera',
                    'output_frame': 'base_footprint',
                    'camera_hfov': 1.204,   # ~69 deg, matches the sim camera + OAK-D
                    'use_sim_time': use_sim_time,
                }],
            )],
        ),
        TimerAction(
            period=6.5,
            actions=[Node(
                package='follow_me_perception',
                executable='target_fusion',
                name='target_fusion',
                output='screen',
                condition=IfCondition(follow),
                parameters=[{
                    'output_frame': 'base_footprint',
                    'use_sim_time': use_sim_time,
                }],
            )],
        ),
        TimerAction(
            period=7.0,
            actions=[Node(
                package='follow_me_perception',
                executable='follow_controller',
                name='follow_controller',
                output='screen',
                condition=IfCondition(follow),
                parameters=[{
                    'cmd_vel_topic': '/cmd_vel',
                    'use_sim_time': use_sim_time,
                }],
            )],
        ),
    ])
