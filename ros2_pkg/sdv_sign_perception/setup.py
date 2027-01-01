import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sdv_sign_perception'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Pranav Sharma',
    maintainer_email='2005pranavsharma@gmail.com',
    description='ROS 2 Jazzy traffic sign perception and ADAS safety advisory package for SDVs',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sign_perception_node = sdv_sign_perception.sign_perception_node:main',
            'live_perception_node = sdv_sign_perception.live_perception_node:main',
            'sdv_safety_monitor = sdv_sign_perception.sdv_safety_monitor:main',
        ],
    },
)
