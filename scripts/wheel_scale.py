"""Estimate a constant depth multiplier from synchronized planar wheel odometry."""

import argparse
import json
from pathlib import Path

import numpy as np


def estimate(rows, odom, offset=(0.0, 0.0), interval=1.0):
    """Compare independent segment displacements without using reference poses."""
    if not rows or not 0 < interval < float("inf"):
        raise ValueError("Need a nonempty trajectory and positive interval")
    times = np.array([row["timestamp"] for row in rows])
    xyz = np.array([row["world_from_cv"] for row in rows])[:, :3, 3]
    if odom.ndim != 2 or odom.shape[1] != 4 or len(odom) < 2:
        raise ValueError("Expected wheel timestamps, x, y and yaw")
    if not all(np.isfinite(v).all() for v in (times, xyz, odom, offset)):
        raise ValueError("Non-finite odometry")
    stamps, x, y, yaw = odom.T
    if not all((np.diff(t) > 0).all() for t in (times, stamps)):
        raise ValueError("Timestamps must be increasing")
    # Convert the wheel base position to the camera centre before resampling.
    dx, dy = offset
    position = np.column_stack(
        (
            np.interp(times, stamps, x + dx * np.cos(yaw) - dy * np.sin(yaw)),
            np.interp(times, stamps, y + dx * np.sin(yaw) + dy * np.cos(yaw)),
        )
    )
    ratios = []
    i = np.searchsorted(times, stamps[0])
    while i < len(times):
        j = np.searchsorted(times, times[i] + interval)
        if j <= i or j >= len(times) or times[j] > stamps[-1]:
            break
        lo, hi = np.searchsorted(stamps, [times[i], times[j]])
        wheel = np.linalg.norm(position[j] - position[i])
        visual = np.linalg.norm(xyz[j] - xyz[i])
        if (
            wheel >= 0.1
            and visual >= 0.05
            and np.max(np.diff(stamps[max(0, lo - 1) : hi + 1])) <= 0.25
            and np.max(np.diff(times[i : j + 1])) <= 0.25
        ):
            ratios.append(wheel / visual)
        i = j
    if len(ratios) < 5:
        raise ValueError("Need five synchronized moving segments")
    factor = float(np.median(ratios))
    mad = float(np.median(np.abs(np.array(ratios) - factor)))
    if mad > 0.1 * factor or not 0.2 <= factor <= 5:
        raise ValueError("Unreliable scale. Check wheel slip, timing and camera offset.")
    return dict(multiplier=factor, segments=len(ratios), median_deviation=mad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed predicted-depth calibration run")
    parser.add_argument("wheel", type=Path, help="Whitespace columns timestamp_s x_m y_m yaw_rad")
    parser.add_argument(
        "--offset", nargs=2, type=float, default=(0.0, 0.0), help="Camera x/y in base, metres"
    )
    args = parser.parse_args()
    metrics = json.loads((args.run / "metrics.json").read_text())
    if metrics["depth_backend"] == "sensor" or metrics.get("revisit"):
        parser.error("Use predicted depth and disable loop closure for calibration")
    rows = [json.loads(line) for line in (args.run / "trajectory.jsonl").read_text().splitlines()]
    result = estimate(rows, np.loadtxt(args.wheel), args.offset)
    scale = float(metrics.get("depth_scale", 1)) * result["multiplier"]
    if not 0.2 <= scale <= 5:
        parser.error("Estimated depth scale outside launcher range")
    print(json.dumps(result, indent=2))
    print(f"--depth-scale {scale:.6f}")


if __name__ == "__main__":
    main()
