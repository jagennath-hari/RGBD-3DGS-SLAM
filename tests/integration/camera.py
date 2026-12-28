"""Feed a real RGB frame on an isolated ROS domain and verify SplatSLAM output."""

import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path as RosPath
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    rgb = cv2.imread(str(args.image))
    if rgb is None or rgb.shape != (480, 640, 3):
        raise ValueError("Expected a readable 640x480 RGB image")
    rclpy.init(args=[])
    node = rclpy.create_node("splatslam_loopback")
    pub = node.create_publisher(Image, "/integration_test/camera", 1)
    msg = Image(height=480, width=640, encoding="bgr8", step=1920, data=rgb.tobytes())
    seen = Counter()
    stamps = {}
    topics = {
        "rgb": Image,
        "depth": Image,
        "camera_info": CameraInfo,
        "odom": Odometry,
        "path": RosPath,
        "points": PointCloud2,
        "metrics/gaussians": Float64,
        "/tf": TFMessage,
    }

    def received(topic, value):
        if topic == "rgb":
            assert value.encoding == "rgb8"
            assert bytes(value.data) == rgb[:, :, ::-1].tobytes()
        elif topic == "depth":
            assert value.encoding == "32FC1"
            assert np.nanmedian(np.frombuffer(value.data, dtype="<f4")) > 0
        elif topic == "camera_info":
            assert value.k[0] > 0 and value.k[4] > 0
        elif topic == "points":
            assert value.width > 0 and value.header.frame_id == "map"
        elif topic == "path":
            assert len(value.poses) > 0
        elif topic == "metrics/gaussians":
            assert value.data > 0
        elif topic == "/tf":
            if not any(t.child_frame_id == "splatslam_camera_optical" for t in value.transforms):
                return
        elif topic == "odom":
            assert value.header.frame_id == "map"
            assert value.child_frame_id == "splatslam_camera_optical"
        if topic in ("rgb", "depth", "camera_info", "odom"):
            stamp = value.header.stamp
            stamps.setdefault(topic, set()).add((stamp.sec, stamp.nanosec))
        seen[topic] += 1

    for topic, msg_type in topics.items():
        name = topic if topic.startswith("/") else "/splatslam/" + topic
        node.create_subscription(
            msg_type, name, lambda value, t=topic: received(t, value), qos_profile_sensor_data
        )
    deadline = time.monotonic() + args.timeout
    next_frame = 0
    verified = False
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
            if pub.get_subscription_count():
                if time.monotonic() >= next_frame:
                    msg.header.stamp = node.get_clock().now().to_msg()
                    pub.publish(msg)
                    next_frame = time.monotonic() + 0.25
            elif verified:
                print("Verified live ROS 2 topics", dict(seen), flush=True)
                return
            if not verified and len(seen) == len(topics) and len(stamps) == 4:
                verified = bool(set.intersection(*stamps.values()))
        raise TimeoutError(
            f"Missing matching messages or camera still subscribed. Got {dict(seen)}"
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
