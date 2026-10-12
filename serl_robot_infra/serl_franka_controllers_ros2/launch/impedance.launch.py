"""
Launch file for starting Franka with the cartesian impedance controller.
This wraps franka_bringup's franka.launch.py with our custom controllers.yaml
and spawns the impedance controller.

Usage:
  ros2 launch serl_franka_controllers_ros2 impedance.launch.py \
    robot_type:=fr3 robot_ip:=172.16.0.2 load_gripper:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # Our custom controllers.yaml
    controllers_yaml = PathJoinSubstitution([
        FindPackageShare('serl_franka_controllers_ros2'),
        'config',
        'controllers.yaml'
    ])

    return LaunchDescription([
        DeclareLaunchArgument('robot_type', default_value='fr3'),
        DeclareLaunchArgument('arm_prefix', default_value=''),
        DeclareLaunchArgument('namespace', default_value=''),
        DeclareLaunchArgument('robot_ip', default_value='172.16.0.2'),
        DeclareLaunchArgument('load_gripper', default_value='false'),
        DeclareLaunchArgument('use_fake_hardware', default_value='false'),
        DeclareLaunchArgument('fake_sensor_commands', default_value='false'),

        # Include franka_bringup launch with our controllers
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    FindPackageShare('franka_bringup'),
                    'launch',
                    'franka.launch.py'
                ])
            ]),
            launch_arguments={
                'robot_type': LaunchConfiguration('robot_type'),
                'arm_prefix': LaunchConfiguration('arm_prefix'),
                'namespace': LaunchConfiguration('namespace'),
                'robot_ip': LaunchConfiguration('robot_ip'),
                # The gripper node runs separately. Always false so a second
                # franka_gripper_node does not share the gripper connection.
                'load_gripper': 'false',
                'use_fake_hardware': LaunchConfiguration('use_fake_hardware'),
                'fake_sensor_commands': LaunchConfiguration('fake_sensor_commands'),
                'controllers_yaml': controllers_yaml,
            }.items(),
        ),

        # Spawn the cartesian impedance controller
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=['cartesian_impedance_controller'],
            output='screen',
        ),
    ])
