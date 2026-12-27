"""Record receipt times of SplatSLAM outputs in a separate ROS 2 process."""

import argparse
import sys
import time

import rclpy
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=240, help="Maximum silent seconds")
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node("splatslam_observer")
    last = time.monotonic()
    got_pose = False
    topics = {
        "rgb": Image,
        "depth": Image,
        "camera_info": CameraInfo,
        "odom": Odometry,
        "path": Path,
        "points": PointCloud2,
        "metrics/frame": Float64,
        "/tf": TFMessage,
    }

    def record(topic, msg):
        nonlocal last, got_pose
        received = time.monotonic()
        if topic == "/tf":
            msg = next(
                (t for t in msg.transforms if t.child_frame_id == "splatslam_camera_optical"),
                None,
            )
            if msg is None:
                return
        if topic == "metrics/frame":
            value = int(msg.data)
        else:
            stamp = msg.header.stamp
            value = stamp.sec * 10**9 + stamp.nanosec
        if topic == "odom":
            got_pose = True
        last = received
        print(f"{topic},{value},{received:.9f}", flush=True)

    try:
        for name, kind in topics.items():
            topic = name if name.startswith("/") else "/splatslam/" + name
            node.create_subscription(kind, topic, lambda msg, n=name: record(n, msg), 10)
        print("topic,stamp_ns_or_index,received_s", flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.25)
            idle = time.monotonic() - last
            if got_pose and idle > 3 and not node.count_publishers("/splatslam/odom"):
                return
            if idle > args.timeout:
                sys.exit("Timed out waiting for SplatSLAM telemetry")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
