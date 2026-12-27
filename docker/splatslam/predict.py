"""Run one UniDepthV2 prediction per arriving RGB frame. Stdout carries only packets."""

import argparse
import os
import signal
import time
from contextlib import ExitStack, nullcontext
from itertools import chain, islice
from pathlib import Path

from stream import HEIGHT, WEIGHTS, WIDTH, finish, valid_count, validate_intrinsics, write_frame


def images(args):
    import cv2
    import numpy as np

    if args.check:
        yield 0.0, np.random.default_rng(42).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        return
    index = 0
    with Path("/data/rgb.txt").open() as rows:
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
            image = cv2.imread(str(Path("/data") / name))
            if image is None or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"Invalid 640x480 RGB frame {name}")
            yield float(stamp), cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_model():
    import torch
    from huggingface_hub import hf_hub_download

    model = torch.hub.load(
        "/opt/UniDepth",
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


def main(pipe):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--backend", default="pytorch")
    parser.add_argument("--fixed-camera", action="store_true")
    args = parser.parse_args()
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


def predict(pipe, args, interrupted):
    import numpy as np
    import torch

    if args.backend.startswith("trt-"):
        torch.cuda.set_stream(torch.cuda.Stream())
    model = load_model()
    use_graph = args.backend == "trt-tuned-graph"
    configure(model, "trt-tuned" if use_graph else args.backend)
    model.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    count = 0
    ros = delivery = nullcontext()
    if os.environ.get("SPLATSLAM_ROS") == "1" and not args.check:
        from ros_camera import Camera
        from ros_sync import FrameSync

        ros = Camera(os.environ.get("SPLATSLAM_RGB_TOPIC"))
        delivery = FrameSync()
    with torch.inference_mode(), ros as camera, delivery as sync:
        stream = camera.frames() if camera and camera.live else iter(images(args))
        fixed_k = None
        if args.fixed_camera:
            # Buffer only the initial observations. Reprocess them with
            # the shared rays so every RGB frame still reaches the mapper.
            initial = list(islice(stream, min(5, args.frames or 5)))
            if not initial:
                raise ValueError("No images for camera estimation")
            cameras = [
                model.infer(torch.from_numpy(rgb).permute(2, 0, 1))["intrinsics"].clone()
                for _, rgb in initial
            ]
            fixed_k = torch.stack(cameras).mean(dim=0)
            stream = chain(initial, stream)
            print(f"Fixed camera estimated from {len(initial)} RGB images", flush=True)
        if use_graph:
            from cuda_graph import SlamGraph

            infer = SlamGraph(model, fixed_k)
            torch.cuda.empty_cache()
        for stamp, rgb in stream:
            start = time.perf_counter()
            image = torch.from_numpy(rgb).permute(2, 0, 1)
            result = infer(image) if use_graph else model.infer(image, camera=fixed_k)
            depth = result["depth"][0, 0].float().cpu().numpy()
            k = (result["intrinsics"] if fixed_k is None else fixed_k)[0].float().cpu().numpy()
            intrinsics = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
            validate_intrinsics(intrinsics)
            elapsed = (time.perf_counter() - start) * 1000
            valid = np.isfinite(depth) & (depth > 0)
            if not valid.any() or (args.check and not valid.all()):
                raise RuntimeError("Invalid UniDepthV2 prediction")
            if args.check:
                print(
                    f"UniDepthV2 inference passed, depth {depth.shape}, estimated camera {intrinsics}"
                )
                return
            if camera:
                # Replay can overlap one inference with tracking. Release the
                # previous image and depth alongside the corresponding pose.
                sync.drain(camera)
            free, total = torch.cuda.mem_get_info()
            write_frame(
                pipe,
                stamp,
                rgb,
                depth,
                torch.cuda.max_memory_allocated(),
                total - free,
                intrinsics,
                elapsed,
            )
            if camera:
                sync.submitted(count, stamp, rgb, depth, intrinsics)
                if camera.live:
                    # Sample the latest live image only once the tracker is ready.
                    sync.drain(camera)
            del result
            count += 1
            if count == args.frames or interrupted():
                break
        if camera:
            sync.drain(camera)
    stopped = interrupted()
    if not valid_count(count, args.frames, stopped):
        raise ValueError(f"Insufficient RGB frames, got {count}")
    finish(pipe, interrupted=stopped)


if __name__ == "__main__":
    # Redirect library and native logging before importing Torch.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)
        main(stream)
