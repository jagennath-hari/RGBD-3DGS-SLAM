"""Optional ROS 2 RGB input and UniDepthV2 publications in the predictor image."""

import signal
from array import array

import numpy as np

from stream import HEIGHT, WIDTH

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


class Camera:
    """Use only the RGB subscription. CameraInfo and depth are predictions."""

    def __init__(self, topic=None):
        self.topic = topic
        self.live = bool(topic)
        self.stop = False
        self.pending = None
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
            if self.node.resolve_topic_name(self.topic) in (
                self.rgb.topic_name,
                self.depth.topic_name,
            ):
                raise ValueError("The live RGB source must differ from the prediction outputs")
            # A slow mapper naturally backpressures the pipe. Take the most recent
            # camera message on the next spin instead of building a latency queue.
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.node.create_subscription(Image, self.topic, self._receive, qos)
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

    def frames(self):
        import rclpy

        previous = float("-inf")
        while rclpy.ok() and not self.stop:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            if self.pending is None:
                continue
            message, self.pending = self.pending, None
            stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
            if stamp <= previous:
                raise ValueError("Live RGB timestamps must increase")
            previous = stamp
            yield stamp, decode_rgb(message)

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
