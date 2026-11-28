"""Obstacle perception: LiDAR ground segmentation -> clustering, plus (camera:=true) GPU segmentation ->
camera-LiDAR object classification. All nodes are lifecycle components in one container with intra-process
communication; the lifecycle manager configures and activates them in order.

    ros2 launch os_bringup perception.launch.py camera:=true engine:=/path/segformer_b2_fp16.engine

Outputs: /perception/objects (LiDAR-only, class UNKNOWN) and, with the camera, /perception/classified_objects.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def nodes(context):
    params = os.path.join(get_package_share_directory("os_bringup"), "config", "perception.yaml")
    sim = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    points = LaunchConfiguration("points").perform(context)
    camera = LaunchConfiguration("camera").perform(context).lower() == "true"
    common = {"use_sim_time": sim}
    ipc = [{"use_intra_process_comms": True}]
    composable = [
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
    ]
    names = ["ground_segmentation", "cluster_detector"]
    if camera:
        composable += [
            ComposableNode(package="os_gpu", plugin="os_gpu::SegmentationNode", name="segmentation",
                           parameters=[params, common, {"engine_path": LaunchConfiguration("engine").perform(context)}],
                           extra_arguments=ipc,
                           remappings=[("~/input/image", LaunchConfiguration("image").perform(context)),
                                       ("~/output/classes", "/perception/camera_classes")]),
            ComposableNode(package="os_nodes", plugin="os_nodes::ObjectClassifierNode", name="object_classifier",
                           parameters=[params, common], extra_arguments=ipc,
                           remappings=[("~/input/objects", "/perception/objects"),
                                       ("~/input/clusters", "/perception/clusters"),
                                       ("~/input/classes", "/perception/camera_classes"),
                                       ("~/input/camera_info", LaunchConfiguration("camera_info").perform(context)),
                                       ("~/output/objects", "/perception/classified_objects")]),
        ]
        names += ["segmentation", "object_classifier"]
    composable.append(
        ComposableNode(package="os_nodes", plugin="os_nodes::HealthMonitorNode", name="health_monitor",
                       parameters=[params, common, {"managed_node": "segmentation" if camera else ""}],
                       remappings=[("~/input/image", LaunchConfiguration("image").perform(context)),
                                   ("~/input/points", points)]))
    container = ComposableNodeContainer(
        name="perception_container", namespace="", package="rclcpp_components", executable="component_container_mt",
        composable_node_descriptions=composable, output="screen")
    manager = Node(package="os_tools", executable="lifecycle_manager", name="lifecycle_manager", output="screen",
                   parameters=[{"node_names": names}, common])
    actions = [container, manager]
    scenario = LaunchConfiguration("fault_scenario").perform(context)
    if scenario:  # SIL: sensors arrive on /raw/..., the injector republishes them (with faults) on /sensing/...
        actions.append(Node(package="os_tools", executable="fault_injector", name="fault_injector", output="screen",
                            parameters=[{"scenario": scenario}, common]))
    if LaunchConfiguration("latency_probe").perform(context).lower() == "true":
        # A separate process, like a downstream consumer: scan in -> object list out, wall time.
        actions.append(Node(package="os_nodes", executable="latency_probe", name="latency_probe", output="screen",
                            remappings=[("~/input/points", points),
                                        ("~/input/objects", "/perception/classified_objects" if camera
                                         else "/perception/objects")]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("points", default_value="/sensing/lidar/points"),
        DeclareLaunchArgument("camera", default_value="false"),
        DeclareLaunchArgument("engine", default_value=""),
        DeclareLaunchArgument("image", default_value="/sensing/camera/image_raw"),
        DeclareLaunchArgument("camera_info", default_value="/sensing/camera/camera_info"),
        DeclareLaunchArgument("latency_probe", default_value="false"),
        DeclareLaunchArgument("fault_scenario", default_value="",
                              description="SIL only: scenario YAML; starts the fault injector on /raw/* topics"),
        OpaqueFunction(function=nodes)])
