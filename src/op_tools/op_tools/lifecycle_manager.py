"""Bring a list of lifecycle nodes up in order (configure, then activate) and report failures.

    ros2 run op_tools lifecycle_manager --ros-args -p node_names:="['ground_segmentation','cluster_detector']"

A node that fails to configure stops the bring-up: later nodes depend on earlier ones' outputs.
"""
import sys

import rclpy
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node


class LifecycleManager(Node):
    def __init__(self):
        super().__init__("lifecycle_manager")
        self.declare_parameter("node_names", [""])
        self.declare_parameter("service_timeout_s", 10.0)
        self.names = [n for n in self.get_parameter("node_names").value if n]
        self.timeout = self.get_parameter("service_timeout_s").value

    def call(self, name, srv_type, service, request):
        cli = self.create_client(srv_type, f"/{name}/{service}")
        if not cli.wait_for_service(timeout_sec=self.timeout):
            raise RuntimeError(f"{name}: /{name}/{service} not available")
        fut = cli.call_async(request)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=self.timeout)
        if fut.result() is None:
            raise RuntimeError(f"{name}: {service} timed out")
        return fut.result()

    def transition(self, name, tid, label):
        if not self.call(name, ChangeState, "change_state", ChangeState.Request(transition=Transition(id=tid))).success:
            raise RuntimeError(f"{name}: {label} failed")
        self.get_logger().info(f"{name}: {label} ok")

    def bring_up(self):
        for tid, label in ((Transition.TRANSITION_CONFIGURE, "configure"), (Transition.TRANSITION_ACTIVATE, "activate")):
            for n in self.names:
                self.transition(n, tid, label)


def main():
    rclpy.init()
    node = LifecycleManager()
    try:
        node.bring_up()
        node.get_logger().info("all nodes active")
        rc = 0
    except RuntimeError as e:
        node.get_logger().error(str(e))
        rc = 1
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(rc)


if __name__ == "__main__":
    main()
