"""Launch file for offline SDV traffic sign perception replay and safety monitoring."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Return the LaunchDescription with configurable replay and monitor arguments."""
    loop_arg = DeclareLaunchArgument('loop', default_value='false')
    pub_img_arg = DeclareLaunchArgument('publish_image', default_value='false')
    tracks_arg = DeclareLaunchArgument('tracks_json', default_value='')
    video_arg = DeclareLaunchArgument('video_path', default_value='')
    confirmed_arg = DeclareLaunchArgument('confirmed_only', default_value='true')
    rate_arg = DeclareLaunchArgument('rate_hz', default_value='24.0')
    min_conf_arg = DeclareLaunchArgument('min_confidence', default_value='0.40')
    stale_timeout_arg = DeclareLaunchArgument('stale_timeout_sec', default_value='1.5')

    return LaunchDescription([
        loop_arg,
        pub_img_arg,
        tracks_arg,
        video_arg,
        confirmed_arg,
        rate_arg,
        min_conf_arg,
        stale_timeout_arg,
        Node(
            package='sdv_sign_perception',
            executable='sdv_safety_monitor',
            name='sdv_safety_monitor',
            output='screen',
            parameters=[{
                'min_confidence': LaunchConfiguration('min_confidence'),
                'stale_timeout_sec': LaunchConfiguration('stale_timeout_sec'),
            }],
        ),
        Node(
            package='sdv_sign_perception',
            executable='sign_perception_node',
            name='sign_perception_node',
            output='screen',
            parameters=[{
                'tracks_json': LaunchConfiguration('tracks_json'),
                'video_path': LaunchConfiguration('video_path'),
                'confirmed_only': LaunchConfiguration('confirmed_only'),
                'publish_image': LaunchConfiguration('publish_image'),
                'loop': LaunchConfiguration('loop'),
                'rate_hz': LaunchConfiguration('rate_hz'),
            }],
        ),
    ])
