# Copyright (c) 2026 Peppermint Robotics. All rights reserved.
#
# Gazebo Harmonic (gz-sim8) simulation — PepperByte robot only (no follow-me).
#
# Brings up the PepperByte robot in the commercial_building world on ROS 2 Jazzy
# via ros_gz. The robot is baked into the world SDF (loads with the scene, so it
# renders reliably in the GUI — no dynamic spawn). robot_state_publisher builds
# the TF tree from the URDF; a ros<->gz bridge exposes the standard topics.
#
# Run:  ros2 launch pepperbyte_bringup gazebo_sim.launch.py
#   world:=commercial_building.sdf   world SDF under pepperbyte_description/worlds
#   headless:=true                   run Gazebo with no GUI (server only)
#   rviz:=true                       also open RViz
#
# The robot spawns static — nothing drives it. To drive it, in another terminal:
#   ros2 run teleop_twist_keyboard teleop_twist_keyboard
# (publishes geometry_msgs/Twist on /cmd_vel, which the bridge feeds to gz DiffDrive)
#
# NOTE: Gazebo rendering needs a real GPU/display. It will NOT run in a headless
# sandbox (NVIDIA EGL / mesa software GL both crash there) — launch this from a
# normal desktop terminal.

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    Command,
    PathJoinSubstitution,
    TextSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    headless = LaunchConfiguration('headless')
    rviz = LaunchConfiguration('rviz')

    desc_share = get_package_share_directory('pepperbyte_description')
    xacro_file = os.path.join(desc_share, 'urdf', 'pepperbyte.urdf.xacro')
    world = LaunchConfiguration('world')
    world_path = PathJoinSubstitution([desc_share, 'worlds', world])

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]),
        value_type=str,
    )

    gz_launch = os.path.join(
        get_package_share_directory('ros_gz_sim'),
        'launch', 'gz_sim.launch.py',
    )

    # Force NVIDIA's EGL vendor for the render engine. On this hybrid/Optimus
    # workstation Gazebo otherwise picks Mesa's EGL, which can't drive the NVIDIA
    # card and crashes render-engine init ("driver (null)") — taking down the
    # server (camera/gpu_lidar sensors) before the GUI can show. Guarded on the
    # vendor file so this is a no-op on machines without NVIDIA (e.g. the Jetson).
    nvidia_egl = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
    egl_env = []
    if os.path.exists(nvidia_egl):
        egl_env = [
            SetEnvironmentVariable('__EGL_VENDOR_LIBRARY_FILENAMES', nvidia_egl),
            SetEnvironmentVariable('__NV_PRIME_RENDER_OFFLOAD', '1'),
            SetEnvironmentVariable('__GLX_VENDOR_LIBRARY_NAME', 'nvidia'),
        ]

    return LaunchDescription(egl_env + [
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'world', default_value='follow_world.sdf',
            description='World SDF filename under pepperbyte_description/worlds '
                        '(follow_world.sdf = open arena; commercial_building.sdf = walled store)'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='Run Gazebo without the GUI (server only)'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='Also open RViz'),

        # --- Gazebo Harmonic: load the world (robot is baked into the SDF) ---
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

        # --- ROS <-> gz bridge (standard robot topics) ---
        #   [ = gz->ros,  ] = ros->gz,  @ = bidirectional
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='gz_bridge',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=[
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                '/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
                '/camera@sensor_msgs/msg/Image[gz.msgs.Image',
                '/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
                '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                '/tf_gz@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            ],
            # gz DiffDrive publishes odom->base_footprint on /tf_gz; feed it to /tf
            remappings=[('/tf_gz', '/tf')],
        ),

        # --- RViz (optional) ---
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            condition=IfCondition(rviz),
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
