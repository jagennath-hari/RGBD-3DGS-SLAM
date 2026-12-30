"""Fixed-size RGB and metric depth packets for the two Docker environments."""

import struct
from typing import NamedTuple

import numpy as np

HEIGHT, WIDTH = 480, 640
# UniDepthV2 ViT-L/14 rounds each image dimension up to a whole patch.
FEATURE_SHAPE = ((HEIGHT + 13) // 14, (WIDTH + 13) // 14, 64)
WEIGHTS = "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9"


class GeometryModel(NamedTuple):
    name: str
    encoder: str
    revision: str
    tokens: int


# Each upstream resize rule produces a 35 x 46 patch grid at 640 x 480.
GEOMETRY_MODELS = {
    "foundationgeo": GeometryModel(
        "FoundationGeo", "v1.1 DINOv3 ViT-L/16", "d2d95d9e8c1c7484b3097292138e4354aee340e2", 1640
    ),
    "depthmaster": GeometryModel(
        "DepthMaster", "MirrorLite ViT-L/14", "add341b64ae9f90372b6483b334ac496a18fe081", 1610
    ),
}
GEOMETRY_MODELS["foundationgeo-trt"] = GEOMETRY_MODELS["foundationgeo"]
HEADER = struct.Struct("<4sdQQ5d")


def validate_intrinsics(intrinsics):
    fx, fy, cx, cy = intrinsics
    if (
        not np.isfinite(intrinsics).all()
        or min(fx, fy) <= 0
        or not (0 < cx < WIDTH and 0 < cy < HEIGHT)
    ):
        raise ValueError("Invalid camera intrinsics")


class ReplayInterrupted(InterruptedError):
    """The producer sent an explicit stop after a complete frame."""


def valid_count(count, limit, interrupted):
    return count > 0 and (limit is None or count == limit or (interrupted and count < limit))


def finish(pipe, *, interrupted=False):
    pipe.write(HEADER.pack(b"INTR" if interrupted else b"DONE", *([0] * 8)))
    pipe.flush()


def write_frame(pipe, stamp, rgb, depth, peak, used, intrinsics, inference_ms, features=None):
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640x480 RGB8")
    if depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.float32:
        raise ValueError("Expected registered float32 axial depth in metres")
    validate_intrinsics(intrinsics)
    if features is not None and (features.shape != FEATURE_SHAPE or features.dtype != np.float16):
        raise ValueError("Invalid semantic feature grid")
    magic = b"UDV3" if features is None else b"UDS1"
    pipe.write(HEADER.pack(magic, stamp, peak, used, *intrinsics, inference_ms))
    pipe.write(rgb.tobytes())
    pipe.write(depth.tobytes())
    if features is not None:
        pipe.write(features.tobytes())
    pipe.flush()


def read_frame(pipe, *, semantics=False):
    def take(size):
        data = pipe.read(size)
        if len(data) != size:
            raise EOFError("RGB-D stream stopped early. Check the input container log.")
        return data

    magic, stamp, peak, used, fx, fy, cx, cy, elapsed = HEADER.unpack(take(HEADER.size))
    if magic in (b"DONE", b"INTR"):
        if any((stamp, peak, used, fx, fy, cx, cy, elapsed)):
            raise ValueError("Invalid RGB-D terminator")
        if magic == b"INTR":
            raise ReplayInterrupted("Replay interrupted by user")
        return None
    intrinsics = (fx, fy, cx, cy)
    validate_intrinsics(intrinsics)
    if magic != (b"UDS1" if semantics else b"UDV3") or not np.isfinite(stamp):
        raise ValueError("Invalid RGB-D packet")
    rgb = np.frombuffer(take(HEIGHT * WIDTH * 3), np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
    depth = np.frombuffer(take(HEIGHT * WIDTH * 4), np.float32).reshape(HEIGHT, WIDTH).copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    if not depth.any():
        raise ValueError(f"No valid depth at {stamp}")
    packet = stamp, rgb, depth, peak, used, intrinsics, elapsed
    if semantics:
        raw = take(int(np.prod(FEATURE_SHAPE)) * 2)
        grid = np.frombuffer(raw, np.float16).reshape(FEATURE_SHAPE)
        if not np.isfinite(grid).all():
            raise ValueError("Nonfinite semantic feature grid")
        return (*packet, grid)
    return packet
