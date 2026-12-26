"""Fixed-size FR3 RGB and UniDepthV2 packets for the two Docker environments."""

import struct

import numpy as np

HEIGHT, WIDTH = 480, 640
K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])
WEIGHTS = "52b349b514bd8b47642f67ac78cb7b5dc5c51dd9"
HEADER = struct.Struct("<4sdQQ")


def write_frame(pipe, stamp, rgb, depth, peak, used):
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640x480 RGB8")
    if depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.float32:
        raise ValueError("Expected registered float32 axial depth in metres")
    pipe.write(HEADER.pack(b"UDV2", stamp, peak, used))
    pipe.write(rgb.tobytes())
    pipe.write(depth.tobytes())
    pipe.flush()


def read_frame(pipe):
    def take(size):
        data = pipe.read(size)
        if len(data) != size:
            raise EOFError("UniDepthV2 stream stopped early. Check the inference container log.")
        return data

    magic, stamp, peak, used = HEADER.unpack(take(HEADER.size))
    if magic != b"UDV2" or not np.isfinite(stamp):
        raise ValueError("Invalid UniDepthV2 packet")
    rgb = np.frombuffer(take(HEIGHT * WIDTH * 3), np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
    depth = np.frombuffer(take(HEIGHT * WIDTH * 4), np.float32).reshape(HEIGHT, WIDTH).copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    if not depth.any():
        raise ValueError(f"No valid UniDepthV2 depth at {stamp}")
    return stamp, rgb, depth, peak, used
