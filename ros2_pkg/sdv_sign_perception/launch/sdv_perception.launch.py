from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    loop_arg = DeclareLaunchArgument('loop', default_value='false')
    pub_img_arg = DeclareLaunchArgument('publish_image', default_value='false')

    return LaunchDescription([
        loop_arg,
        pub_img_arg,
        Node(
            package='sdv_sign_perception',
            executable='sdv_safety_monitor',
            name='sdv_safety_monitor',
            output='screen',
            parameters=[{'min_confidence': 0.40}],
        ),
        Node(
            package='sdv_sign_perception',
            executable='sign_perception_node',
            name='sign_perception_node',
            output='screen',
            parameters=[{
                'confirmed_only': True,
                'publish_image': LaunchConfiguration('publish_image'),
                'loop': LaunchConfiguration('loop'),
                'rate_hz': 24.0,
            }],
        ),
    ])
