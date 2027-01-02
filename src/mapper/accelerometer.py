"""Causal gravity observations from TUM Kinect accelerometer logs."""

import numpy as np


class Accelerometer:
    """Read TUM timestamps and apparent gravity in m/s² for RGB replay."""

    def __init__(self, path):
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 4 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError("Expected finite TUM accelerometer rows with timestamp ax ay az")
        self.stamps = rows[:, 0].copy()
        if not np.all(np.diff(self.stamps) > 0):
            raise ValueError("Accelerometer timestamps must increase")
        # TUM's apparent down vector has negative Z when the camera tilts
        # toward the floor. OpenCV optical coordinates have positive Z forward.
        self.down = rows[:, 1:] * [1.0, 1.0, -1.0]

    def sample(self, stamp):
        """Return (camera-frame apparent gravity, noise sigma) in m/s² or None."""
        # Use only the preceding 150 ms. Require at least 80 ms of coverage
        # and reject windows containing a dropout or ending on stale data.
        start, stop = np.searchsorted(self.stamps, [stamp - 0.15, stamp], side="right")
        times = self.stamps[start:stop]
        if (
            len(times) < 5
            or times[-1] - times[0] < 0.08
            or stamp - times[-1] > 0.04
            or np.max(np.diff(times)) > 0.04
        ):
            return None

        window = self.down[start:stop]
        center = np.median(window, axis=0)
        mismatch = abs(np.linalg.norm(center) - 9.81)
        spread = np.median(np.linalg.norm(window - center, axis=1))
        mid = len(window) // 2
        drift = np.linalg.norm(np.median(window[mid:], axis=0) - np.median(window[:mid], axis=0))
        # Magnitude alone misses horizontal acceleration. Reject shocks and
        # rapid direction changes, and reduce the weight during milder motion.
        if mismatch > 1.5 or spread > 1.5 or drift > 1.25:
            return None
        sigma = np.linalg.norm([0.1, 0.3 * spread, 0.4 * drift, 0.5 * max(0.0, mismatch - 0.5)])
        return center, float(sigma)
