"""ROS 2 camera inputs and stamp-matched publications for the mapper."""

import signal
from array import array

import numpy as np

from stream import HEIGHT, WIDTH, validate_intrinsics

CAMERA_FRAME = "splatslam_camera_optical"


def ros_time(stamp):
    from builtin_interfaces.msg import Time

    sec, nanosec = divmod(round(stamp * 1_000_000_000), 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)


def decode_rgb(message):
    """Decode a padded ROS image into an owned, contiguous HWC RGB array."""
    if (message.height, message.width) != (HEIGHT, WIDTH):
        raise ValueError("SplatSLAM expects 640x480 camera images")
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError("SplatSLAM expects rgb8 or bgr8")
    if message.step < WIDTH * 3 or len(message.data) != HEIGHT * message.step:
        raise ValueError("Invalid camera image stride or size")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(HEIGHT, message.step)
    rgb = rows[:, : WIDTH * 3].reshape(HEIGHT, WIDTH, 3)
    if message.encoding == "bgr8":
        rgb = rgb[:, :, ::-1]
    return rgb.copy()


def decode_depth(message, scale=None):
    """Convert a registered ROS depth image to metres, keeping missing pixels at zero."""
    if (message.height, message.width) != (HEIGHT, WIDTH):
        raise ValueError("Depth must be aligned to the 640x480 RGB image")
    formats = {"16UC1": ("u2", 0.001), "32FC1": ("f4", 1.0)}
    if message.encoding not in formats:
        raise ValueError("Depth must be 16UC1 or 32FC1")
    kind, default_scale = formats[message.encoding]
    dtype = np.dtype((">" if message.is_bigendian else "<") + kind)
    if message.step < WIDTH * dtype.itemsize or len(message.data) != HEIGHT * message.step:
        raise ValueError("Invalid depth image stride or size")
    depth = np.ndarray(
        (HEIGHT, WIDTH), dtype=dtype, buffer=message.data, strides=(message.step, dtype.itemsize)
    ).astype(np.float32)
    depth *= default_scale if scale is None else scale
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    return depth


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Camera:
    """Sample the latest RGB and optional aligned depth when the mapper is ready."""

    def __init__(self, topic=None, info_topic=None, depth_topic=None, depth_scale=None):
        self.topic = topic
        self.info_topic = info_topic
        self.depth_topic = depth_topic
        self.depth_scale = float(depth_scale) if depth_scale not in (None, "") else None
        if self.depth_scale is not None and (
            not np.isfinite(self.depth_scale) or self.depth_scale <= 0
        ):
            raise ValueError("Depth scale must be positive and finite")
        self.intrinsics = None
        sources = [name for name in (topic, info_topic, depth_topic) if name]
        if len(set(sources)) != len(sources) or any(
            name.lstrip("/").startswith("splatslam/") for name in sources
        ):
            raise ValueError("Camera inputs must be distinct and outside /splatslam/")
        self.live = bool(topic)
        self.stop = False
        self.pending = self.pending_depth = None
        self.handlers = {}

    def __enter__(self):
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import CameraInfo, Image

        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("splatslam_camera")
        self.rgb = self.node.create_publisher(Image, "/splatslam/rgb", 1)
        self.depth = self.node.create_publisher(Image, "/splatslam/depth", 1)
        self.info = self.node.create_publisher(CameraInfo, "/splatslam/camera_info", 1)
        if self.live:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.node.create_subscription(Image, self.topic, self._receive, qos)
            if self.info_topic:
                self.node.create_subscription(CameraInfo, self.info_topic, self._calibrate, qos)
                print(f"Waiting for calibration on {self.info_topic}", flush=True)
            if self.depth_topic:
                self.node.create_subscription(Image, self.depth_topic, self._receive_depth, qos)
                print(
                    f"Waiting for aligned depth on {self.depth_topic} (within 15 ms of RGB)",
                    flush=True,
                )
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.handlers[sig] = signal.signal(sig, self._stop)
            print(f"Listening for 640x480 RGB on {self.topic}", flush=True)
        return self

    def __exit__(self, *exc):
        import rclpy

        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)
        self.node.destroy_node()
        rclpy.try_shutdown()

    def _stop(self, *_):
        self.stop = True

    def _receive(self, message):
        self.pending = message

    def _receive_depth(self, message):
        self.pending_depth = message

    def _calibrate(self, message):
        if (message.height, message.width) != (HEIGHT, WIDTH):
            raise ValueError("CameraInfo must describe the 640x480 RGB image")
        # P describes rectified RGB. Drivers without P can provide a pinhole K.
        if message.p[0] and message.p[5]:
            k = (message.p[0], message.p[5], message.p[2], message.p[6])
        else:
            k = (message.k[0], message.k[4], message.k[2], message.k[5])
        validate_intrinsics(k)
        if self.intrinsics is not None and not np.allclose(self.intrinsics, k):
            raise ValueError("Live mapping requires fixed camera intrinsics")
        self.intrinsics = k

    def _pair(self):
        if self.pending is None or (self.info_topic and self.intrinsics is None):
            return None
        if self.depth_topic:
            if self.pending_depth is None:
                return None
            delta = stamp_ns(self.pending) - stamp_ns(self.pending_depth)
            if abs(delta) > 15_000_000:
                if delta < 0:
                    self.pending = None
                else:
                    self.pending_depth = None
                return None
        pair = self.pending, self.pending_depth
        self.pending = self.pending_depth = None
        return pair

    def frames(self):
        import rclpy

        previous = float("-inf")
        while rclpy.ok() and not self.stop:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            pair = self._pair()
            if pair is None:
                continue
            message, depth = pair
            stamp = stamp_ns(message) / 1_000_000_000
            if stamp <= previous:
                raise ValueError("Live RGB timestamps must increase")
            previous = stamp
            yield (
                stamp,
                decode_rgb(message),
                decode_depth(depth, self.depth_scale) if depth is not None else None,
            )

    def publish(self, stamp, rgb, depth, intrinsics):
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import Header

        header = Header(stamp=ros_time(stamp), frame_id=CAMERA_FRAME)
        for pub, data, encoding in ((self.rgb, rgb, "rgb8"), (self.depth, depth, "32FC1")):
            msg = Image(header=header, width=WIDTH, height=HEIGHT, encoding=encoding)
            msg.step = data.nbytes // HEIGHT
            msg.data = array("B", data.tobytes())
            pub.publish(msg)
        fx, fy, cx, cy = map(float, intrinsics)
        info = CameraInfo(header=header, width=WIDTH, height=HEIGHT)
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = np.eye(3).ravel().tolist()
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info.publish(info)
