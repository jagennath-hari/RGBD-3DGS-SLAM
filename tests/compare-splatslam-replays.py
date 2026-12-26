"""Compare matched RGB-only SLAM trajectories in their shared first-frame coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(directory):
    report = json.loads((directory / "metrics.json").read_text())
    rows = [json.loads(line) for line in (directory / "trajectory.jsonl").read_text().splitlines()]
    if len(rows) < 2 or len(rows) != report["frames"]:
        raise ValueError(f"Incomplete trajectory in {directory}")
    poses = np.array([row["world_from_cv"] for row in rows])
    if not np.allclose(poses[0], np.eye(4)) or not np.isfinite(poses).all():
        raise ValueError("Expected finite poses starting at the identity")
    return report, [row["timestamp"] for row in rows], poses


def summarize(values):
    return dict(
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        final=float(values[-1]),
        maximum=float(values.max()),
        worst_index=int(values.argmax()),
    )


def compare(reference, candidate):
    ref, times, a = load(reference)
    run, stamps, b = load(candidate)
    if times != stamps:
        raise ValueError("RGB timestamps differ")
    for key in (
        "splatslam",
        "unidepth",
        "weights",
        "seed",
        "tracking_steps",
        "mapping_steps",
        "steps",
        "window",
        "max_points",
        "depth_loss_weight",
    ):
        if ref[key] != run[key]:
            raise ValueError(f"Different {key}")
    deltas = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    # trace(Ra.T @ Rb) is the elementwise inner product of the two rotations.
    trace = (a[:, :3, :3] * b[:, :3, :3]).sum(axis=(1, 2))
    angles = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    return dict(
        frames=len(times),
        reference=ref.get("depth_backend", "pytorch"),
        candidate=run.get("depth_backend", "pytorch"),
        translation_m=summarize(deltas),
        rotation_deg=summarize(angles),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
