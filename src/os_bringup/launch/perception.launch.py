"""LiDAR obstacle perception: ground segmentation -> cluster detection, composed in one process.

    ros2 launch os_bringup perception.launch.py use_sim_time:=true

Both nodes are lifecycle components in one container with intra-process communication, so the obstacle
cloud is handed over as a pointer, not serialised. The lifecycle manager configures and activates them.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    params = os.path.join(get_package_share_directory("os_bringup"), "config", "perception.yaml")
    sim = LaunchConfiguration("use_sim_time")
    points = LaunchConfiguration("points")
    common = {"use_sim_time": sim}
    ipc = [{"use_intra_process_comms": True}]
    container = ComposableNodeContainer(
        name="perception_container", namespace="", package="rclcpp_components", executable="component_container_mt",
        composable_node_descriptions=[
            ComposableNode(package="os_nodes", plugin="os_nodes::GroundSegmentationNode", name="ground_segmentation",
                           parameters=[params, common], extra_arguments=ipc,
                           remappings=[("~/input/points", points),
                                       ("~/output/obstacle_points", "/perception/obstacle_points"),
                                       ("~/output/ground_points", "/perception/ground_points")]),
            ComposableNode(package="os_nodes", plugin="os_nodes::ClusterDetectorNode", name="cluster_detector",
                           parameters=[params, common], extra_arguments=ipc,
                           remappings=[("~/input/obstacle_points", "/perception/obstacle_points"),
                                       ("~/output/objects", "/perception/objects"),
                                       ("~/output/clusters", "/perception/clusters"),
                                       ("~/output/markers", "/perception/markers")]),
        ],
        output="screen")
    manager = Node(package="os_tools", executable="lifecycle_manager", name="lifecycle_manager", output="screen",
                   parameters=[{"node_names": ["ground_segmentation", "cluster_detector"]}, common])
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("points", default_value="/sensing/lidar/points"),
        container, manager])
