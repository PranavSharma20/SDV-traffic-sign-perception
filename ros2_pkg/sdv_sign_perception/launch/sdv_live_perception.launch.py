"""Launch file for live camera/rosbag traffic sign perception and ADAS safety monitoring."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Return the LaunchDescription for live image-topic inference."""
    weights_arg = DeclareLaunchArgument('weights', default_value='')
    topic_arg = DeclareLaunchArgument('image_topic', default_value='/sdv/camera/image_raw')
    device_arg = DeclareLaunchArgument('device', default_value='cpu')
    conf_arg = DeclareLaunchArgument('conf', default_value='0.25')
    pub_img_arg = DeclareLaunchArgument('publish_image', default_value='false')
    min_conf_arg = DeclareLaunchArgument('min_confidence', default_value='0.40')
    stale_timeout_arg = DeclareLaunchArgument('stale_timeout_sec', default_value='1.5')

    return LaunchDescription([
        weights_arg,
        topic_arg,
        device_arg,
        conf_arg,
        pub_img_arg,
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
            executable='live_perception_node',
            name='live_perception_node',
            output='screen',
            parameters=[{
                'weights': LaunchConfiguration('weights'),
                'image_topic': LaunchConfiguration('image_topic'),
                'device': LaunchConfiguration('device'),
                'conf': LaunchConfiguration('conf'),
                'publish_image': LaunchConfiguration('publish_image'),
            }],
        ),
    ])
