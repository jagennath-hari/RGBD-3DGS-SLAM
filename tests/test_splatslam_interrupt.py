"""Exercise the actual predictor loop and wire format with synthetic CPU inputs."""

import io
import os
import signal
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "splatslam"))
import predict
from stream import HEADER, HEIGHT, WIDTH, ReplayInterrupted, finish, read_frame, valid_count


class InterruptDuringRGB(io.BytesIO):
    def write(self, payload):
        if len(payload) == HEIGHT * WIDTH * 3:
            signal.raise_signal(signal.SIGINT)
        return super().write(payload)


class InterruptTests(unittest.TestCase):
    def test_signal_during_payload_saves_one_complete_frame(self):
        for ros in (False, True):
            with self.subTest(ros=ros):
                image = np.full((HEIGHT, WIDTH, 3), 127, np.uint8)
                depth = np.full((HEIGHT, WIDTH), 2, np.float32)
                intrinsics = np.array([[520, 0, 320], [0, 510, 240], [0, 0, 1]])
                model = MagicMock()
                result = {"depth": MagicMock(), "intrinsics": MagicMock()}
                result["depth"][0, 0].float().cpu().numpy.return_value = depth
                result["intrinsics"][0].float().cpu().numpy.return_value = intrinsics
                model.infer.return_value = result
                torch = MagicMock()
                torch.cuda.mem_get_info.return_value = (10, 30)
                torch.cuda.max_memory_allocated.return_value = 5
                camera_module, sync_module = MagicMock(), MagicMock()
                camera = camera_module.Camera.return_value.__enter__.return_value
                camera.live = False
                sync = sync_module.FrameSync.return_value.__enter__.return_value
                pipe = InterruptDuringRGB()
                previous = signal.getsignal(signal.SIGINT)
                with (
                    patch.dict(
                        sys.modules, torch=torch, ros_camera=camera_module, ros_sync=sync_module
                    ),
                    patch.dict(os.environ, SPLATSLAM_ROS=str(int(ros)), SPLATSLAM_RGB_TOPIC=""),
                    patch.object(sys, "argv", ["predict.py", "--frames", "3"]),
                    patch.object(predict, "load_model", return_value=model),
                    patch.object(predict, "images", return_value=[(i, image) for i in range(3)]),
                ):
                    predict.main(pipe)
                self.assertEqual(signal.getsignal(signal.SIGINT), previous)
                model.infer.assert_called_once()
                if ros:
                    sync.submitted.assert_called_once()
                    self.assertEqual(sync.method_calls[-1][0], "drain")
                else:
                    sync_module.FrameSync.assert_not_called()
                pipe.seek(0)
                packet = read_frame(pipe)
                np.testing.assert_array_equal(packet[1], image)
                np.testing.assert_array_equal(packet[2], depth)
                with self.assertRaises(ReplayInterrupted):
                    read_frame(pipe)
                self.assertEqual(pipe.read(), b"")

    def test_calibrated_depth_skips_inference_and_preserves_inputs(self):
        image = np.full((HEIGHT, WIDTH, 3), 42, np.uint8)
        depth = np.full((HEIGHT, WIDTH), 1.25, np.float32)
        camera_module, sync_module = MagicMock(), MagicMock()
        camera = camera_module.Camera.return_value.__enter__.return_value
        camera.frames.return_value = iter([(12.5, image, depth)])
        camera.intrinsics = (520, 521, 320, 240)
        camera.stop = True
        pipe = io.BytesIO()
        with (
            patch.dict(sys.modules, torch=None, ros_camera=camera_module, ros_sync=sync_module),
            patch.dict(
                os.environ,
                SPLATSLAM_ROS="1",
                SPLATSLAM_RGB_TOPIC="/rgb",
                SPLATSLAM_INFO_TOPIC="/info",
                SPLATSLAM_DEPTH_TOPIC="/depth",
            ),
            patch.object(sys, "argv", ["predict.py", "--frames", "10"]),
            patch.object(predict, "load_model") as load,
        ):
            predict.main(pipe)
        load.assert_not_called()
        pipe.seek(0)
        stamp, rgb, measured, peak, used, intrinsics, elapsed = read_frame(pipe)
        self.assertEqual((stamp, peak, used, elapsed), (12.5, 0, 0, 0))
        self.assertEqual(intrinsics, camera.intrinsics)
        np.testing.assert_array_equal(rgb, image)
        np.testing.assert_array_equal(measured, depth)
        with self.assertRaises(ReplayInterrupted):
            read_frame(pipe)

    def test_check_and_live_use_existing_signal_handlers(self):
        for args, topic in ((["--check"], ""), ([], "/camera/image")):
            with (
                self.subTest(args=args, topic=topic),
                patch.object(sys, "argv", ["predict.py", *args]),
                patch.dict(os.environ, SPLATSLAM_RGB_TOPIC=topic),
                patch.object(predict, "predict"),
                patch.object(signal, "signal") as install_handler,
            ):
                predict.main(io.BytesIO())
                install_handler.assert_not_called()

    def test_only_explicit_interrupt_permits_short_count(self):
        self.assertTrue(valid_count(1, 3, True))
        self.assertFalse(valid_count(1, 3, False))
        for interrupted in (False, True):
            self.assertTrue(valid_count(3, 3, interrupted))
            self.assertTrue(valid_count(3, None, interrupted))
            self.assertFalse(valid_count(4, 3, interrupted))
            self.assertFalse(valid_count(0, None, interrupted))

    def test_terminators_and_truncation(self):
        for interrupted in (False, True):
            pipe = io.BytesIO()
            finish(pipe, interrupted=interrupted)
            wire = pipe.getvalue()
            self.assertEqual(len(wire), HEADER.size)
            with self.assertRaises(EOFError):
                read_frame(io.BytesIO(wire[:-1]))
            with self.assertRaises(ValueError):
                read_frame(io.BytesIO(wire[:-1] + b"\x01"))
            if not interrupted:
                self.assertIsNone(read_frame(io.BytesIO(wire)))
        with self.assertRaises(EOFError):
            read_frame(io.BytesIO())


if __name__ == "__main__":
    unittest.main()
