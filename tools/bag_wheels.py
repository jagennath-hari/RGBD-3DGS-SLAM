"""Write the wheel odometry of a ROS bag as timestamp_s x_m y_m yaw_rad (pip install rosbags)."""

import argparse
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def read(bag, topic):
    rows = []
    with AnyReader([bag], default_typestore=get_typestore(Stores.ROS1_NOETIC)) as reader:
        for connection, _, raw in reader.messages(
            [c for c in reader.connections if c.topic == topic]
        ):
            message = reader.deserialize(raw, connection.msgtype)
            stamp, pose = message.header.stamp, message.pose.pose
            q = pose.orientation
            yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
            rows.append((stamp.sec + stamp.nanosec * 1e-9, pose.position.x, pose.position.y, yaw))
    if not rows:
        raise SystemExit(f"No odometry on {topic}")
    rows = np.array(rows)
    rows = rows[np.r_[True, np.diff(rows[:, 0]) > 0]]
    rows[:, 3] = np.unwrap(rows[:, 3])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--topic", default="/pose", help="nav_msgs/Odometry topic (TUM Pioneer: /pose)"
    )
    args = parser.parse_args()
    np.savetxt(args.output, read(args.bag, args.topic), fmt="%.6f")
