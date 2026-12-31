"""Exercise the actual predictor loop and wire format with synthetic CPU inputs."""

import io
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/camera"))
import predict
from scripts.benchmark_foundation import compare
from stream import (
    FOUNDATIONGEO,
    HEADER,
    HEIGHT,
    WIDTH,
    ReplayInterrupted,
    finish,
    read_frame,
    valid_count,
)


class WeightDownloadTests(unittest.TestCase):
    def setUp(self):
        # Exercise the real retry loop without the GPU image or a network connection.
        hub = MagicMock()
        self.download = hub.hf_hub_download
        modules = {
            "torch": MagicMock(),
            "huggingface_hub": hub,
            "requests.exceptions": MagicMock(ConnectionError=ConnectionError, Timeout=TimeoutError),
        }
        with patch.dict(sys.modules, modules):
            from geometry_camera import _download_weights

            self.fetch = _download_weights

    @patch("time.sleep")
    def test_transient_errors_retry_the_same_revision(self, sleep):
        self.download.side_effect = [TimeoutError(), ConnectionError(), "weights.pt"]
        self.assertEqual(self.fetch(), "weights.pt")
        request = call(
            "mxliu-hku/FoundationGeo-1.1", "FoundationGeo.pt", revision=FOUNDATIONGEO.revision
        )
        self.assertEqual(self.download.call_args_list, [request] * 3)
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])

    @patch("time.sleep")
    def test_download_stops_after_three_timeouts(self, sleep):
        self.download.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.fetch()
        self.assertEqual(self.download.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    @patch("time.sleep")
    def test_invalid_revision_fails_immediately(self, sleep):
        self.download.side_effect = ValueError("invalid revision")
        with self.assertRaisesRegex(ValueError, "invalid revision"):
            self.fetch()
        self.download.assert_called_once()
        sleep.assert_not_called()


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

    def test_depth_topic_only_uses_model_for_initial_camera(self):
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        measured = np.full((HEIGHT, WIDTH), 1.25, np.float32)
        stream = iter((float(i), image, measured) for i in range(7))
        camera = MagicMock(live=True, info_topic=None, depth_topic="/depth")
        args = MagicMock(
            backend="foundationgeo-trt",
            semantics=False,
            intrinsics=None,
            fixed_camera=True,
            frames=None,
        )
        model, torch = MagicMock(), MagicMock()
        torch.cuda.mem_get_info.return_value = (10, 30)
        k = torch.stack.return_value.mean.return_value
        k[0].float().cpu().numpy.return_value = np.array([[500, 0, 320], [0, 501, 240], [0, 0, 1]])
        with (
            patch.dict(sys.modules, torch=torch),
            patch.object(predict, "load_model", return_value=model) as load,
            patch.object(sys, "stdout", io.StringIO()),
        ):
            packets = list(predict.predictions(stream, args, camera))
        load.assert_called_once_with("foundationgeo-trt", False)
        self.assertEqual(model.infer.call_count, 5)
        self.assertEqual(len(packets), 7)
        for packet in packets:
            self.assertIs(packet[2], measured)
            self.assertEqual(packet[3], (500, 501, 320, 240))

    def test_supplied_calibration_replaces_the_estimate(self):
        image = np.full((HEIGHT, WIDTH, 3), 42, np.uint8)
        supplied = (517.3, 516.5, 318.6, 255.3)
        k = [[[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]]]
        replay = MagicMock(live=False)
        live = MagicMock(live=True, info_topic="/info", depth_topic=None, intrinsics=supplied)
        for camera, value in ((None, supplied), (replay, supplied), (live, None)):
            with self.subTest(camera=camera):
                model, torch = MagicMock(), MagicMock()
                torch.tensor.return_value[0].float().cpu().numpy.return_value = np.array(k[0])
                torch.cuda.mem_get_info.return_value = (10, 30)
                args = MagicMock(backend="foundationgeo", fixed_camera=False, intrinsics=value)
                stream = iter([(i, image, None) for i in range(3)])
                with (
                    patch.dict(sys.modules, torch=torch),
                    patch.object(predict, "load_model", return_value=model),
                ):
                    packets = list(predict.predictions(stream, args, camera))
                self.assertEqual([packet[3] for packet in packets], [supplied] * 3)
                self.assertEqual(torch.tensor.call_args.args[0], k)
                # One inference per frame, with no extra pass to estimate the camera.
                self.assertEqual(model.infer.call_count, 3)
                for prediction in model.infer.call_args_list:
                    self.assertIs(prediction.kwargs["camera"], torch.tensor.return_value)

    def test_invalid_calibration_fails_before_loading_the_model(self):
        for value in ("500,500,320", "0,500,320,240", "nan,500,320,240", "500,500,700,240"):
            with (
                self.subTest(value=value),
                patch.object(sys, "argv", ["predict.py", "--intrinsics", value]),
                patch.object(sys, "stderr", io.StringIO()),
                patch.object(predict, "load_model") as load,
                self.assertRaises(SystemExit),
            ):
                predict.main(io.BytesIO())
            load.assert_not_called()

    def test_scale_multiplies_predictions_and_not_the_sensor(self):
        image = np.full((HEIGHT, WIDTH, 3), 42, np.uint8)
        raw = np.full((HEIGHT, WIDTH), 2, np.float32)
        raw[0] = 0
        k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        for sensor, expected in ((None, raw * np.float32(1.25)), (raw, raw)):
            with self.subTest(sensor=sensor is not None):
                model, torch = MagicMock(), MagicMock()
                prediction = model.infer.return_value["depth"][0, 0]
                prediction.float.return_value.cpu.return_value.numpy.return_value = raw
                torch.tensor.return_value[0].float().cpu().numpy.return_value = k
                torch.cuda.mem_get_info.return_value = (10, 30)
                args = MagicMock(
                    backend="foundationgeo",
                    fixed_camera=False,
                    semantics=False,
                    intrinsics=(500, 500, 320, 240),
                    depth_scale=1.25,
                )
                with (
                    patch.dict(sys.modules, torch=torch),
                    patch.object(predict, "load_model", return_value=model),
                ):
                    packet = next(predict.predictions(iter([(0, image, sensor)]), args, None))
                self.assertEqual(packet[2].dtype, np.float32)
                np.testing.assert_array_equal(packet[2], expected)

    def test_depth_calibration_uses_matching_reliable_pixels(self):
        # Factors 1.2, 1.3 and 1.4, then too few pixels, a depth image 50 ms away
        # and an image beyond --frames.
        predicted = np.full((HEIGHT, WIDTH), 2, np.float32)
        measured, rows = {}, "# stamp name\n  # indented\n"
        for i, factor in enumerate((1.2, 1.3, 1.4, 2, 2, 2)):
            depth = np.full((HEIGHT, WIDTH), round(2 * factor * 5000), np.uint16)
            if i < 3:
                depth[:300], depth[300:460] = 0, 40000  # missing, then beyond 6 metres
            elif i == 3:
                depth[7:] = 0
            measured[f"depth/{i}.png"] = depth
            rows += f"{i + (0.05 if i == 4 else 0.02)} depth/{i}.png # inline\n"
        cv2, torch, model = MagicMock(IMREAD_UNCHANGED=-1), MagicMock(), MagicMock()
        cv2.imread.side_effect = lambda path, _: measured["/".join(Path(path).parts[-2:])]
        prediction = model.infer.return_value["depth"][0, 0]
        prediction.float.return_value.cpu.return_value.numpy.return_value = predicted
        k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        torch.tensor.return_value[0].float().cpu().numpy.return_value = k
        torch.cuda.mem_get_info.return_value = (10, 30)
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        command = ["predict.py", "--calibrate-depth", "--frames", "5"]
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "depth.txt").write_text(rows)
            output, pipe = io.StringIO(), io.BytesIO()
            with (
                patch.dict(sys.modules, cv2=cv2, torch=torch),
                patch.dict(os.environ, SPLATSLAM_RGB_DIR=directory),
                patch.object(predict, "images", return_value=((float(i), image) for i in range(6))),
                patch.object(predict, "load_model", return_value=model),
                patch.object(sys, "argv", [*command, "--intrinsics", "500,500,320,240"]),
                patch.object(sys, "stdout", output),
            ):
                predict.main(pipe)
        self.assertEqual(pipe.getvalue(), b"")
        self.assertEqual(output.getvalue(), "--depth-scale 1.300 from 3 images, 1.200 to 1.400\n")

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


class DepthComparisonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inputs = dict(stamps=[1.0], K=np.eye(3), features=np.array([[[[1.0, 0.0]]]]))
        np.savez(self.root / "foundationgeo.npz", depth=[[1.0, 2.0, 0.0]], **self.inputs)

    def candidate(self, depth, **overrides):
        np.savez(self.root / "foundationgeo-trt.npz", depth=[depth], **(self.inputs | overrides))

    def test_depth_error_on_shared_pixels_and_mask_disagreement(self):
        self.candidate([1.0, 3.0, 1.0])
        result = compare(self.root)
        self.assertAlmostEqual(result["depth_mae_m"], 0.5)
        self.assertAlmostEqual(result["depth_abs_rel"], 0.25)
        self.assertAlmostEqual(result["mask_disagreement"], 1 / 3)
        self.assertAlmostEqual(result["feature_cosine"], 1.0)

    def test_mismatched_inputs(self):
        for changed in (dict(stamps=[2.0]), dict(K=np.eye(3) * 2)):
            self.candidate([1.0, 2.0, 0.0], **changed)
            with self.assertRaisesRegex(ValueError, "Different frames or calibration"):
                compare(self.root)

    def test_invalid_or_disjoint_predictions(self):
        for depth in ([np.inf, 1, 0], [np.nan, 1, 0], [-1, 1, 0], [0, 0, 1]):
            self.candidate(depth)
            with self.assertRaises(ValueError):
                compare(self.root)
