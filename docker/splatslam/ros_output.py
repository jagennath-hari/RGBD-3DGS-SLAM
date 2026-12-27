"""Forward SplatSLAM estimates to a CPU-only ROS 2 node over a bounded pipe.

The mapper imports only the writer functions. ROS packages stay in the
UniDepth image, which has an independent Python and CUDA environment.
"""

import math
import signal
import socket
import struct
import sys
import time
from array import array
from collections import deque

import numpy as np

METRICS = (
    "frame",
    "fps",
    "inference_ms",
    "tracking_ms",
    "mapping_ms",
    "tracking_loss",
    "depth_loss",
    "gaussians",
    "keyframes",
    "pruned",
    "vram_mib",
)
# After the magic: count, sensor time, world_from_cv (3x4), scalar metrics.
HEADER = struct.Struct(f"<I{13 + len(METRICS)}d")
POINT_BYTES = 16
MAX_POINTS = 60_000
VIEW_FRAME = "splatslam_z_up"


def cloud_bytes(xyz, dc):
    """ROS PointCloud2 xyz + PCL packed RGB from degree-zero Gaussian colors."""
    count = len(xyz)
    if count > MAX_POINTS or xyz.shape != (count, 3) or dc.shape != xyz.shape:
        raise ValueError("Unexpected Gaussian map shape")
    points = np.empty((count, 4), dtype="<f4")
    points[:, :3] = xyz
    rgb = (dc * 0.28209479177387814 + 0.5).clip(0, 1)
    colors = points.view(np.uint8).reshape(count, POINT_BYTES)
    colors[:, 12:15] = np.rint(255 * rgb[:, ::-1])
    colors[:, 15] = 0
    return points.tobytes()


def write_update(pipe, entry, pose, model, used, started):
    count = entry["gaussians"]
    # Send map updates at keyframes and every fifth frame between them.
    cloud = b""
    if entry["index"] % 5 == 0 or entry.get("keyframe"):
        cloud = cloud_bytes(
            model.means.detach().cpu().numpy(), model.features_dc.detach().cpu().numpy()
        )
    inference, _, tracking, mapping = entry["ms"]
    values = (
        entry["index"],
        1 / max(time.perf_counter() - started, 1e-9),
        inference,
        tracking,
        mapping,
        entry.get("tracking_loss", 0),
        entry["weighted_depth_loss"],
        count,
        entry.get("keyframes", 0),
        entry["removed"],
        used / 2**20,
    )
    pipe.write(b"SSP1")
    pipe.write(
        HEADER.pack(
            len(cloud) // POINT_BYTES, entry["timestamp"], *pose[:3].flatten().tolist(), *values
        )
    )
    pipe.write(cloud)
    pipe.flush()


def read_update(pipe):
    def take(size):
        data = pipe.read(size)
        if len(data) != size:
            raise EOFError("SplatSLAM mapper stopped before finishing ROS output")
        return data

    magic = take(4)
    if magic == b"DONE":
        return None
    if magic != b"SSP1":
        raise ValueError("Invalid SplatSLAM ROS stream")
    count, stamp, *values = HEADER.unpack(take(HEADER.size))
    if count > MAX_POINTS or not np.isfinite(values).all() or not np.isfinite(stamp):
        raise ValueError("Invalid SplatSLAM ROS update")
    return stamp, np.array(values[:12]).reshape(3, 4), values[12:], take(count * POINT_BYTES)


class Outputs:
    def __init__(self, node):
        from geometry_msgs.msg import Point, Quaternion, TransformStamped
        from nav_msgs.msg import Odometry, Path
        from sensor_msgs.msg import PointCloud2, PointField
        from std_msgs.msg import Float64
        from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

        self.tf = TransformBroadcaster(node)
        # TF stores the child pose in its parent. The inverse rotation maps
        # optical (right, down, forward) to display (right, forward, up).
        view = TransformStamped(child_frame_id=VIEW_FRAME)
        view.header.frame_id = "map"
        view.transform.rotation = Quaternion(x=math.sqrt(0.5), w=math.sqrt(0.5))
        self.static_tf = StaticTransformBroadcaster(node)
        self.static_tf.sendTransform(view)
        self.odom = node.create_publisher(Odometry, "/splatslam/odom", 10)
        self.path = node.create_publisher(Path, "/splatslam/path", 1)
        self.points = node.create_publisher(PointCloud2, "/splatslam/points", 1)
        self.xy = node.create_publisher(Point, "/splatslam/trajectory_xy", 10)
        self.metrics = [
            node.create_publisher(Float64, f"/splatslam/metrics/{key}", 10) for key in METRICS
        ]
        self.fields = [
            PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(("x", "y", "z", "rgb"))
        ]
        # Keep publication cost bounded on long live runs. The full trajectory
        # and all later camera revisions remain in trajectory.jsonl.
        self.history = deque(maxlen=4096)

    def publish(self, stamp, matrix, values, cloud):
        from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped, Vector3
        from nav_msgs.msg import Odometry, Path
        from scipy.spatial.transform import Rotation
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Float64, Header

        from ros_camera import CAMERA_FRAME, ros_time

        header = Header(stamp=ros_time(stamp), frame_id="map")
        x, y, z = matrix[:, 3].tolist()
        qx, qy, qz, qw = Rotation.from_matrix(matrix[:, :3]).as_quat().tolist()
        pose = PoseStamped(header=header)
        pose.pose.position = Point(x=x, y=y, z=z)
        pose.pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
        odom = Odometry(header=header, child_frame_id=CAMERA_FRAME)
        odom.pose.pose = pose.pose
        self.odom.publish(odom)
        transform = TransformStamped(header=header, child_frame_id=CAMERA_FRAME)
        transform.transform.translation = Vector3(x=x, y=y, z=z)
        transform.transform.rotation = pose.pose.orientation
        self.tf.sendTransform(transform)
        self.history.append(pose)
        self.path.publish(Path(header=header, poses=list(self.history)))
        # The map uses the first optical frame. Ground-plane plotting uses X/Z.
        self.xy.publish(Point(x=x, y=z, z=y))
        for publisher, value in zip(self.metrics, values, strict=True):
            publisher.publish(Float64(data=value))
        if cloud:
            self.points.publish(
                PointCloud2(
                    header=header,
                    height=1,
                    width=len(cloud) // POINT_BYTES,
                    fields=self.fields,
                    point_step=POINT_BYTES,
                    row_step=len(cloud),
                    data=array("B", cloud),
                    is_dense=True,
                )
            )


def main():
    import rclpy

    from rclpy.signals import SignalHandlerOptions
    from ros_sync import acknowledge

    # The predictor handles Ctrl-C and terminates the stream after the last frame.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("splatslam_output")
    try:
        outputs = Outputs(node)
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            while (packet := read_update(sys.stdin.buffer)) is not None:
                outputs.publish(*packet)
                stamp, _, metrics, _ = packet
                acknowledge(sender, metrics[0], stamp)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
