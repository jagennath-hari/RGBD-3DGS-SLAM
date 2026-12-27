"""Fixed-size RGB and UniDepthV2 packets for the two Docker environments."""

import struct

import numpy as np

HEIGHT, WIDTH = 480, 640
WEIGHTS = "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9"
HEADER = struct.Struct("<4sdQQ5d")


def validate_intrinsics(intrinsics):
    fx, fy, cx, cy = intrinsics
    if (
        not np.isfinite(intrinsics).all()
        or min(fx, fy) <= 0
        or not (0 < cx < WIDTH and 0 < cy < HEIGHT)
    ):
        raise ValueError("Invalid UniDepthV2 camera estimate")


class ReplayInterrupted(InterruptedError):
    """The producer sent an explicit stop after a complete frame."""


def valid_count(count, limit, interrupted):
    return count > 0 and (limit is None or count == limit or (interrupted and count < limit))


def finish(pipe, *, interrupted=False):
    pipe.write(HEADER.pack(b"INTR" if interrupted else b"DONE", *([0] * 8)))
    pipe.flush()


def write_frame(pipe, stamp, rgb, depth, peak, used, intrinsics, inference_ms):
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640x480 RGB8")
    if depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.float32:
        raise ValueError("Expected registered float32 axial depth in metres")
    validate_intrinsics(intrinsics)
    pipe.write(HEADER.pack(b"UDV3", stamp, peak, used, *intrinsics, inference_ms))
    pipe.write(rgb.tobytes())
    pipe.write(depth.tobytes())
    pipe.flush()


def read_frame(pipe):
    def take(size):
        data = pipe.read(size)
        if len(data) != size:
            raise EOFError("UniDepthV2 stream stopped early. Check the inference container log.")
        return data

    magic, stamp, peak, used, fx, fy, cx, cy, elapsed = HEADER.unpack(take(HEADER.size))
    if magic in (b"DONE", b"INTR"):
        if any((stamp, peak, used, fx, fy, cx, cy, elapsed)):
            raise ValueError("Invalid UniDepthV2 terminator")
        if magic == b"INTR":
            raise ReplayInterrupted("Replay interrupted by user")
        return None
    intrinsics = (fx, fy, cx, cy)
    validate_intrinsics(intrinsics)
    if magic != b"UDV3" or not np.isfinite(stamp):
        raise ValueError("Invalid UniDepthV2 packet")
    rgb = np.frombuffer(take(HEIGHT * WIDTH * 3), np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
    depth = np.frombuffer(take(HEIGHT * WIDTH * 4), np.float32).reshape(HEIGHT, WIDTH).copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    if not depth.any():
        raise ValueError(f"No valid UniDepthV2 depth at {stamp}")
    return stamp, rgb, depth, peak, used, intrinsics, elapsed
