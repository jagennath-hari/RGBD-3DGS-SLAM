"""CPU bridge checks. Run inside the ROS predictor image for the DDS round trip."""

import io
import os
import signal
import socket
import sys
import tempfile
import time
import unittest
from array import array
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/camera"))
from ros_camera import CAMERA_FRAME, Camera, decode_depth, decode_rgb
from ros_output import (
    MAX_POINTS,
    METRICS,
    VIEW_FRAME,
    Outputs,
    ReferencePath,
    cloud_bytes,
    read_update,
    write_update,
)
from ros_sync import FrameSync, acknowledge
from stream import HEIGHT, WIDTH


class FrameSyncTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.address = str(Path(directory.name) / "frame.sock")
        self.sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(self.sender.close)
        self.images = []
        self.camera = SimpleNamespace(publish=lambda *frame: self.images.append(frame))

    def test_release_only_one_matching_frame(self):
        with FrameSync(self.address, timeout=1) as sync:
            for index in (0, 1):
                frame = (10.25 + index, "rgb", "depth", "intrinsics")
                sync.submitted(index, *frame)
                with self.assertRaisesRegex(RuntimeError, "still pending"):
                    sync.submitted(index + 1, *frame)
                self.assertEqual(len(self.images), index)
                acknowledge(self.sender, index, frame[0], self.address)
                sync.drain(self.camera)
                sync.drain(self.camera)
                self.assertEqual(len(self.images), index + 1)
                self.assertEqual(self.images[-1], frame)

    def test_missing_and_mismatched_acknowledgements(self):
        with FrameSync(self.address, timeout=0.05) as sync:
            sync.submitted(4, 3.5, None, None, None)
            for index, stamp in ((3, 3.5), (4, 3.6)):
                acknowledge(self.sender, index, stamp, self.address)
                with self.assertRaisesRegex(RuntimeError, "Unexpected acknowledgement"):
                    sync.drain(self.camera)
            with self.assertRaisesRegex(RuntimeError, "Timed out waiting for ROS frame 4"):
                sync.drain(self.camera)
            self.assertEqual(self.images, [])


class BridgeTests(unittest.TestCase):
    def test_reference_uses_one_rigid_anchor_and_skips_gaps(self):
        truth = ReferencePath(
            io.StringIO(
                "1.00 0 0 0 0 0 0 1\n1.00 4 5 0 0 0 1 1\n1.10 4 7 0 0 0 1 1\n1.50 4 9 0 0 0 1 1\n"
            )
        )
        pose = np.eye(4)[:3]
        pose[:, 3] = [1, 2, 3]
        self.assertIsNone(truth.position(0.9, pose))
        np.testing.assert_allclose(truth.position(1.05, pose), [1, 2, 3])
        pose[:, 3] = 100
        np.testing.assert_allclose(truth.position(1.1, pose), [2, 2, 3])
        self.assertIsNone(truth.position(1.2, pose))
        np.testing.assert_allclose(truth.position(1.5, pose), [4, 2, 3])
        self.assertIsNone(truth.position(1.6, pose))

    def test_reference_rejects_invalid_poses(self):
        for text in ("1 2 3", "2 0 0 0 0 0 0 1\n1 0 0 0 0 0 0 1"):
            with self.assertRaises(ValueError):
                ReferencePath(io.StringIO(text))

    def test_decode_padded_images(self):
        rows = np.zeros((HEIGHT, WIDTH * 3 + 8), np.uint8)
        rows[:, :3] = [10, 20, 30]
        msg = SimpleNamespace(
            height=HEIGHT,
            width=WIDTH,
            step=rows.shape[1],
            data=rows.tobytes(),
            encoding="bgr8",
        )
        image = decode_rgb(msg)
        self.assertTrue(image.flags.c_contiguous and image.flags.writeable)
        self.assertEqual(image[-1, 0].tolist(), [30, 20, 10])
        msg.encoding = "rgb8"
        self.assertEqual(decode_rgb(msg)[-1, 0].tolist(), [10, 20, 30])
        for field, invalid in (
            ("width", 1),
            ("step", 1),
            ("encoding", "16UC1"),
            ("data", b""),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                decode_rgb(SimpleNamespace(**(vars(msg) | {field: invalid})))

    def test_registered_depth(self):
        rows = np.full((HEIGHT, WIDTH + 3), 1500, dtype=">u2")
        rows[:, 0] = 0
        message = SimpleNamespace(
            height=HEIGHT,
            width=WIDTH,
            encoding="16UC1",
            is_bigendian=True,
            step=rows.strides[0],
            data=rows.tobytes(),
        )
        depth = decode_depth(message)
        self.assertEqual(depth.dtype, np.float32)
        self.assertEqual(depth.shape, (HEIGHT, WIDTH))
        np.testing.assert_allclose(depth[-1, :2], [0, 1.5])
        np.testing.assert_allclose(decode_depth(message, 0.002)[-1, :2], [0, 3])
        values = np.ones((HEIGHT, WIDTH), "<f4")
        values[:, :4] = [np.nan, -1, np.inf, 2.25]
        message.data = values.tobytes()
        message.encoding, message.is_bigendian, message.step = "32FC1", False, WIDTH * 4
        np.testing.assert_allclose(decode_depth(message)[0, :4], [0, 0, 0, 2.25])
        for field, invalid in (("width", 1), ("step", 1), ("encoding", "rgb8"), ("data", b"")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                decode_depth(SimpleNamespace(**(vars(message) | {field: invalid})))

    def test_live_pairing_requires_calibration_and_fresh_depth(self):
        def image(ms):
            stamp = SimpleNamespace(sec=10, nanosec=ms * 1_000_000)
            return SimpleNamespace(header=SimpleNamespace(stamp=stamp))

        camera = Camera("/rgb", "/info", "/depth")
        camera._receive(image(2))
        camera._receive_depth(image(3))
        self.assertIsNone(camera._pair())
        info = SimpleNamespace(
            height=HEIGHT, width=WIDTH, k=[520, 0, 320, 0, 521, 240, 0, 0, 1], p=[0] * 12
        )
        camera._calibrate(info)
        self.assertEqual(camera.intrinsics, (520, 521, 320, 240))
        self.assertIsNotNone(camera._pair())
        camera._receive(image(40))
        self.assertIsNone(camera._pair())
        camera._receive_depth(image(20))
        self.assertIsNone(camera._pair())
        camera._receive_depth(image(70))
        self.assertIsNone(camera._pair())
        camera._receive(image(71))
        self.assertIsNotNone(camera._pair())
        info.p = [510, 0, 319, 0, 0, 511, 239, 0, 0, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "fixed"):
            camera._calibrate(info)
        other = Camera("/rgb", "/info")
        other._calibrate(info)
        self.assertEqual(other.intrinsics, (510, 511, 319, 239))
        info.p[0] = float("nan")
        with self.assertRaises(ValueError):
            other._calibrate(info)

    def test_color_packing_and_bounds(self):
        cloud = cloud_bytes(np.array([[1, 2, 3]]), np.array([[3, 0, -3]]))
        self.assertEqual(np.frombuffer(cloud, "<f4")[:3].tolist(), [1, 2, 3])
        self.assertEqual(cloud[12:], bytes([0, 128, 255, 0]))
        with self.assertRaises(ValueError):
            cloud_bytes(np.empty((MAX_POINTS + 1, 3)), np.empty((MAX_POINTS + 1, 3)))

    def test_pose_packet_and_early_eof(self):
        stream = io.BytesIO()
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        entry = dict(
            index=1,
            ms=[5, 10, 20, 30],
            weighted_depth_loss=0.2,
            gaussians=4,
            removed=2,
            timestamp=12.25,
        )
        write_update(stream, entry, pose, None, 2**20, time.perf_counter())
        stream.write(b"DONE")
        stream.seek(0)
        stamp, matrix, values, cloud = read_update(stream)
        self.assertEqual(stamp, entry["timestamp"])
        np.testing.assert_array_equal(pose[:3], matrix)
        self.assertEqual(dict(zip(METRICS, values))["pruned"], 2)
        self.assertEqual(dict(zip(METRICS, values))["vram_mib"], 1)
        self.assertEqual(cloud, b"")
        self.assertIsNone(read_update(stream))
        with self.assertRaises(EOFError):
            read_update(io.BytesIO(stream.getvalue()[:20]))
        with self.assertRaises(ValueError):
            read_update(io.BytesIO(b"junk"))

    @unittest.skipUnless(
        find_spec("rclpy") and os.environ.get("ROS_LOCALHOST_ONLY") == "1",
        "Run in the ROS 2 image with ROS_LOCALHOST_ONLY=1 for DDS",
    )
    def test_ros_round_trip(self):
        import rclpy
        from geometry_msgs.msg import Point
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from scipy.spatial.transform import Rotation
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from std_msgs.msg import Float64
        from tf2_msgs.msg import TFMessage

        with Camera("/camera/test") as camera:
            truth = ReferencePath(io.StringIO("10.2 0 0 0 0 0 0 1\n10.3 1 1 0 0 0 0 1"))
            bridge = Outputs(camera.node, truth)
            frames = camera.frames()
            source = camera.node.create_publisher(Image, "/camera/test", 1)
            incoming = Image(height=HEIGHT, width=WIDTH, step=WIDTH * 3, encoding="rgb8")
            incoming.header.stamp.sec = 10
            incoming.header.stamp.nanosec = 250000000
            incoming.data = array("B", bytes(HEIGHT * WIDTH * 3))
            observed = {}
            topics = {
                "odom": Odometry,
                "path": Path,
                "trajectory_xy": Point,
                "trajectory_xy/ground_truth": Point,
                "points": PointCloud2,
                "rgb": Image,
                "depth": Image,
                "camera_info": CameraInfo,
                "metrics/fps": Float64,
                "tf": TFMessage,
            }
            for key, typ in topics.items():
                topic = "/tf" if key == "tf" else "/splatslam/" + key
                camera.node.create_subscription(
                    typ, topic, lambda msg, name=key: observed.update({name: msg}), 1
                )
            # Subscribe after the one-time broadcast, as a late-opening dashboard would.
            topics["tf_static"] = TFMessage
            camera.node.create_subscription(
                TFMessage,
                "/tf_static",
                lambda msg: observed.update(tf_static=msg),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            timer = camera.node.create_timer(4, camera._stop)
            source.publish(incoming)
            stamp, rgb, depth = next(frames)
            self.assertIsNone(depth)
            timer.cancel()
            self.assertEqual(stamp, 10.25)
            camera.publish(stamp, rgb, np.ones((HEIGHT, WIDTH), np.float32), (500, 500, 320, 240))
            pose = np.eye(4)[:3]
            pose[:, 3] = [1, 2, 3]
            cloud = cloud_bytes(np.array([[1, 2, 3]]), np.zeros((1, 3)))
            bridge.publish(stamp, pose, [1.0] * len(METRICS), cloud)
            deadline = time.monotonic() + 4
            while len(observed) < len(topics) and time.monotonic() < deadline:
                rclpy.spin_once(camera.node, timeout_sec=0.1)
            self.assertEqual(set(observed), set(topics))
            self.assertEqual(observed["odom"].child_frame_id, CAMERA_FRAME)
            for name in ("trajectory_xy", "trajectory_xy/ground_truth"):
                self.assertEqual(observed[name], observed["odom"].pose.pose.position)
            self.assertEqual(observed["depth"].encoding, "32FC1")
            self.assertEqual(observed["camera_info"].k[0], 500)
            self.assertEqual(observed["tf"].transforms[0].transform.translation.y, 2)
            (view,) = observed["tf_static"].transforms
            self.assertEqual((view.header.frame_id, view.child_frame_id), ("map", VIEW_FRAME))
            offset = view.transform.translation
            self.assertEqual((offset.x, offset.y, offset.z), (0, 0, 0))
            q = view.transform.rotation
            display_from_map = Rotation.from_quat([q.x, q.y, q.z, q.w]).inv()
            np.testing.assert_allclose(
                display_from_map.apply(np.eye(3)),
                [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                atol=1e-12,
            )
            for key in ("odom", "points", "path"):
                self.assertEqual(observed[key].header.frame_id, "map")
            self.assertEqual(bytes(observed["points"].data), cloud)
            self.assertEqual(observed["path"].poses[0].pose, observed["odom"].pose.pose)
            self.assertEqual(observed["odom"].pose.pose.orientation.w, 1)
            self.assertEqual(observed["points"].width, 1)
            self.assertEqual(observed["path"].poses[0].pose.position.z, 3)
            for key in ("odom", "path", "points", "rgb", "depth", "camera_info"):
                self.assertEqual(observed[key].header.stamp, incoming.header.stamp)
            signal.raise_signal(signal.SIGINT)
            self.assertIsNone(next(frames, None))
