"""Per-run delivery acknowledgements. No images, depth or poses cross this channel."""

import socket
import struct

ADDRESS = "/run/splatslam/delivered.sock"
FRAME = struct.Struct("<Qd")


class FrameSync:
    """Bound work in Docker's buffered pipes to one pose awaiting publication."""

    def __init__(self, address=ADDRESS, timeout=60):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.settimeout(timeout)
        self.address = address
        self.pending = None

    def __enter__(self):
        self.socket.bind(self.address)
        return self

    def __exit__(self, *exc):
        self.socket.close()

    def submitted(self, index, stamp, rgb, depth, intrinsics):
        if self.pending is not None:
            raise RuntimeError("Previous ROS frame still pending")
        self.pending = (index, stamp, rgb, depth, intrinsics)

    def drain(self, camera):
        if self.pending is None:
            return
        index, stamp, rgb, depth, intrinsics = self.pending
        try:
            ack = self.socket.recv(FRAME.size + 1)
        except TimeoutError as exc:
            raise RuntimeError(f"Timed out waiting for ROS frame {index}") from exc
        if ack != FRAME.pack(index, stamp):
            raise RuntimeError(f"Unexpected acknowledgement for ROS frame {index}")
        camera.publish(stamp, rgb, depth, intrinsics)
        self.pending = None


def acknowledge(sender, index, stamp, address=ADDRESS):
    sender.sendto(FRAME.pack(int(index), stamp), address)
