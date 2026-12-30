"""Predict missing depth or calibration from RGB. Stdout carries only packets."""

import argparse
import os
import signal
import time
from contextlib import ExitStack, nullcontext
from itertools import chain, islice
from pathlib import Path

from stream import GEOMETRY_MODELS, HEIGHT, WEIGHTS, WIDTH, finish, valid_count, validate_intrinsics, write_frame


def images(args):
    import cv2
    import numpy as np

    if args.check:
        yield 0.0, np.random.default_rng(42).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        return
    index = 0
    data = Path(os.environ.get("SPLATSLAM_RGB_DIR", "/data"))
    with (data / "rgb.txt").open() as rows:
        for row in rows:
            row = row.partition("#")[0].strip()
            if not row:
                continue
            stamp, name = row.split()
            index += 1
            if index <= args.start or (index - 1 - args.start) % args.stride:
                continue
            if Path(name).parent != Path("rgb"):
                raise ValueError(f"Expected a relative rgb/ path, got {name}")
            image = cv2.imread(str(data / name))
            if image is None or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"Invalid 640x480 RGB frame {name}")
            yield float(stamp), cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_model():
    import torch
    from huggingface_hub import hf_hub_download

    model = torch.hub.load(
        os.environ.get("UNIDEPTH_DIR", "/opt/UniDepth"),
        "UniDepth",
        version="v2",
        backbone="vitl14",
        pretrained=False,
        source="local",
    )
    path = hf_hub_download("lpiccinelli/unidepth-v2-vitl14", "pytorch_model.bin", revision=WEIGHTS)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def configure(model, backend):
    import inspect

    import torch

    if backend == "pytorch":
        return
    # The pinned infer() enables CUDA autocast internally. Bypass its decorators
    # under inference_mode so FP32 controls and explicit casts are meaningful.
    model.infer = inspect.unwrap(type(model).infer).__get__(model)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if backend == "fp32":
        return
    if backend.startswith("probe-"):
        from trt_encoder import probe

        probe(model, backend.removeprefix("probe-"))
    else:
        from trt_encoder import enable_tensorrt

        enable_tensorrt(model, backend.removeprefix("trt-"))


def calibration(text):
    """Parse FX,FY,CX,CY in pixels before loading the model."""
    try:
        intrinsics = tuple(float(x) for x in text.split(","))
        validate_intrinsics(intrinsics)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected positive FX,FY and a principal point inside {WIDTH}x{HEIGHT}, got {text}"
        ) from None
    return intrinsics


def positive(text):
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text}")
    return value


def main(pipe):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--backend", default="pytorch")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--fixed-camera", action="store_true")
    camera.add_argument("--intrinsics", type=calibration, metavar="FX,FY,CX,CY")
    parser.add_argument("--semantics", action="store_true")
    parser.add_argument("--depth-scale", type=positive, default=1.0)
    parser.add_argument("--calibrate-depth", action="store_true")
    args = parser.parse_args()
    if args.semantics and (
        args.backend not in ("trt-tuned-graph", *GEOMETRY_MODELS) or os.environ.get("SPLATSLAM_DEPTH_TOPIC")
    ):
        parser.error("Semantic regions require predicted depth with trt-tuned-graph, foundationgeo, foundationgeo-trt or depthmaster")
    if args.calibrate_depth:
        calibrate_depth(args)
        return
    interrupted = False

    def request_stop(*_):
        # Never raise inside the header, RGB payload, depth payload or ROS drain.
        nonlocal interrupted
        interrupted = True

    with ExitStack() as stack:
        if not args.check and not os.environ.get("SPLATSLAM_RGB_TOPIC"):
            previous = signal.signal(signal.SIGINT, request_stop)
            stack.callback(signal.signal, signal.SIGINT, previous)
        predict(pipe, args, lambda: interrupted)


def predictions(stream, args, camera):
    """Yield depth, intrinsics and inference statistics for each input sample."""
    if camera and camera.live and camera.info_topic and camera.depth_topic:
        # Calibrated RGB-D uses the CPU-only ROS image, which has no Torch.
        for stamp, rgb, depth in stream:
            yield stamp, rgb, depth, camera.intrinsics, 0, 0, 0.0, None
        return

    import torch

    if args.backend.startswith("trt-") or args.backend == "foundationgeo-trt":
        torch.cuda.set_stream(torch.cuda.Stream())
    use_graph = args.backend == "trt-tuned-graph"
    if args.backend in GEOMETRY_MODELS:
        from geometry_camera import GeometryCamera

        model = GeometryCamera(args.backend, args.semantics)
    else:
        model = load_model()
        configure(model, "trt-tuned" if use_graph else args.backend)
        model.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        fixed_k = None
        supplied = args.intrinsics
        if camera and camera.live and camera.info_topic:
            # frames() waits for valid calibration before returning the first image.
            first = next(stream, None)
            if first is None:
                return
            stream = chain((first,), stream)
            supplied = camera.intrinsics
        if supplied:
            fx, fy, cx, cy = supplied
            fixed_k = torch.tensor(
                [[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], dtype=torch.float32, device="cuda"
            )
        elif args.fixed_camera:
            initial = list(islice(stream, min(5, args.frames or 5)))
            if not initial:
                return
            cameras = [
                model.infer(torch.from_numpy(rgb).permute(2, 0, 1))["intrinsics"].clone()
                for _, rgb, _ in initial
            ]
            fixed_k = torch.stack(cameras).mean(dim=0)
            stream = chain(initial, stream)
            print(f"Fixed camera estimated from {len(initial)} RGB images", flush=True)
        if camera and camera.live and camera.depth_topic and fixed_k is not None:
            # Only calibration required inference. Free the model for mapping.
            del model
            torch.cuda.empty_cache()
            use_graph = False
        if use_graph:
            from cuda_graph import SlamGraph

            infer = SlamGraph(model, fixed_k, semantics=args.semantics)
            torch.cuda.empty_cache()
        for stamp, rgb, depth in stream:
            start = time.perf_counter()
            k = fixed_k
            features = None
            if depth is None or k is None:
                image = torch.from_numpy(rgb).permute(2, 0, 1)
                result = infer(image) if use_graph else model.infer(image, camera=fixed_k)
                if depth is None:
                    depth = result["depth"][0, 0].float().cpu().numpy() * args.depth_scale
                if k is None:
                    k = result["intrinsics"]
                if args.semantics:
                    features = result["features"].cpu().numpy()
                del result
            k = k[0].float().cpu().numpy()
            intrinsics = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
            elapsed = (time.perf_counter() - start) * 1000
            free, total = torch.cuda.mem_get_info()
            yield (
                stamp,
                rgb,
                depth,
                intrinsics,
                torch.cuda.max_memory_allocated(),
                total - free,
                elapsed,
                features,
            )


def calibrate_depth(args):
    """Compare predictions with sensor depth from the same camera and print one scale."""
    import cv2
    import numpy as np

    data = Path(os.environ.get("SPLATSLAM_RGB_DIR", "/data"))
    lines = (data / "depth.txt").read_text().splitlines()
    rows = [line.partition("#")[0].split() for line in lines]
    sensor = [(float(row[0]), row[1]) for row in rows if row]
    if not sensor:
        raise ValueError("depth.txt lists no images")
    scales = []
    stream = ((stamp, rgb, None) for stamp, rgb in islice(images(args), args.frames))
    for stamp, _, depth, *_ in predictions(stream, args, None):
        measured_stamp, name = min(sensor, key=lambda row: abs(row[0] - stamp))
        if abs(measured_stamp - stamp) > 0.03:
            continue
        measured = cv2.imread(str(data / name), cv2.IMREAD_UNCHANGED)
        if measured is None or measured.shape != depth.shape or measured.dtype != np.uint16:
            raise ValueError(f"Expected 640x480 16-bit depth in {name}")
        measured = measured / 5000  # TUM depth units per metre
        # Keep the range where consumer depth sensors are reliable.
        valid = (measured > 0.3) & (measured < 6) & (depth > 0)
        if valid.sum() >= 5000:
            scales.append(np.median(measured[valid] / depth[valid]))
    if not scales:
        raise ValueError("No RGB image has enough sensor depth within 30 ms")
    camera_id = os.getenv("SPLATSLAM_CAMERA_ID")
    if camera_id and len(scales) >= 3:
        from depth_profiles import identity, save

        key = identity(camera_id, args.backend, args.intrinsics)
        stats = dict(images=len(scales), minimum=float(min(scales)), maximum=float(max(scales)),
                     stride=args.stride, start=args.start, source="registered sensor depth")
        save(os.getenv("XDG_CACHE_HOME", "/cache"), key, round(float(np.median(scales)), 3), stats)
        print(f"Saved {camera_id} profile for {args.backend}. Reuse with --depth-scale auto")
    elif camera_id:
        print("Profile unchanged. At least three matched frames are needed for automatic reuse.")
    print(
        f"--depth-scale {np.median(scales):.3f} from {len(scales)} images, "
        f"{min(scales):.3f} to {max(scales):.3f}"
    )


def predict(pipe, args, interrupted):
    import numpy as np

    count = 0
    ros = delivery = nullcontext()
    if os.environ.get("SPLATSLAM_ROS") == "1" and not args.check:
        from ros_camera import Camera
        from ros_sync import FrameSync

        ros = Camera(
            os.environ.get("SPLATSLAM_RGB_TOPIC"),
            os.environ.get("SPLATSLAM_INFO_TOPIC"),
            os.environ.get("SPLATSLAM_DEPTH_TOPIC"),
            os.environ.get("SPLATSLAM_DEPTH_SCALE"),
        )
        delivery = FrameSync()
    with ros as camera, delivery as sync:
        if camera and camera.live:
            stream = camera.frames()
        else:
            stream = ((stamp, rgb, None) for stamp, rgb in images(args))
        for stamp, rgb, depth, intrinsics, peak, used, elapsed, features in predictions(
            stream, args, camera
        ):
            validate_intrinsics(intrinsics)
            valid = np.isfinite(depth) & (depth > 0)
            if not valid.any():
                raise RuntimeError("Invalid depth image")
            if args.check:
                masked = args.backend in GEOMETRY_MODELS
                if masked:
                    valid |= depth == 0
                if not valid.all():
                    raise RuntimeError("Invalid depth image")
                if args.semantics and (features is None or not np.isfinite(features).all()):
                    raise RuntimeError("Missing or invalid region features")
                name = GEOMETRY_MODELS[args.backend].name if masked else "UniDepthV2"
                print(f"{name} inference passed, depth {depth.shape}, camera {intrinsics}")
                return
            if camera:
                # Replay can overlap one inference with tracking. Release the
                # previous image and depth alongside the corresponding pose.
                sync.drain(camera)
            write_frame(pipe, stamp, rgb, depth, peak, used, intrinsics, elapsed, features)
            if camera:
                sync.submitted(count, stamp, rgb, depth, intrinsics)
                if camera.live:
                    # Sample the latest live image only once the tracker is ready.
                    sync.drain(camera)
            count += 1
            if count == args.frames or interrupted():
                break
        if camera:
            sync.drain(camera)
    stopped = interrupted() or bool(camera and camera.live and camera.stop)
    if not valid_count(count, args.frames, stopped):
        raise ValueError(f"Insufficient RGB frames, got {count}")
    finish(pipe, interrupted=stopped)


if __name__ == "__main__":
    # Redirect library and native logging before importing Torch.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)
        main(stream)
