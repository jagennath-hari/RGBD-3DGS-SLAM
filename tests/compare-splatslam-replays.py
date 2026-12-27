"""Compare RGB-only trajectories globally and over overlapping local motion windows."""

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


def pose_differences(a, b):
    deltas = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    # The skew part supplies 2 sin(theta). Using it with 2 cos(theta) avoids
    # spurious angles near zero from rounding in the saved rotation matrices.
    rotation = a[:, :3, :3].transpose(0, 2, 1) @ b[:, :3, :3]
    skew = rotation - rotation.transpose(0, 2, 1)
    sine = np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1)
    cosine = np.trace(rotation, axis1=1, axis2=2) - 1
    angles = np.rad2deg(np.arctan2(sine, cosine))
    return dict(translation_m=summarize(deltas), rotation_deg=summarize(angles))


def local_motion(a, b, lag):
    """Compare inv(T[i]) @ T[i+lag] in each starting camera's coordinates.

    The worst index identifies the zero-based start of a window. Short replays
    still report global differences, with null summaries for the missing windows.
    """
    if lag < 1:
        raise ValueError("Motion lag must be positive")
    if len(a) <= lag:
        return dict(lag_frames=lag, windows=0, translation_m=None, rotation_deg=None)
    relative_a = np.linalg.solve(a[:-lag], a[lag:])
    relative_b = np.linalg.solve(b[:-lag], b[lag:])
    return dict(lag_frames=lag, windows=len(a) - lag, **pose_differences(relative_a, relative_b))


def compare(reference, candidate, lag=30, *, allow_tracker_change=False, allow_camera_change=False):
    ref, times, a = load(reference)
    run, stamps, b = load(candidate)
    if times != stamps:
        raise ValueError("RGB timestamps differ")
    if allow_tracker_change or allow_camera_change:
        if ref.get("depth_backend", "pytorch") != run.get("depth_backend", "pytorch"):
            raise ValueError("Different depth_backend in tracking or camera comparison")
    if not allow_tracker_change and ref["splatslam"] != run["splatslam"]:
        raise ValueError("Different splatslam")
    if not allow_camera_change and ref.get("intrinsics_source") != run.get("intrinsics_source"):
        raise ValueError("Different intrinsics_source")
    profile = ref.get("profile", "splatslam")
    if profile != run.get("profile", "splatslam"):
        raise ValueError("Different profile")
    # Older runs used an eight-pixel grid and only the original tracker
    # extrapolated motion. Keep their comparisons valid.
    if ref.get("seed_spacing", 8) != run.get("seed_spacing", 8):
        raise ValueError("Different seed_spacing")

    if ref.get("rotation_keyframes", False) != run.get("rotation_keyframes", False):
        raise ValueError("Different rotation_keyframes")

    def motion_mode(info):
        enabled = info.get("motion_prior", profile == "splatslam")
        return info.get("motion_mode", "last" if enabled else None)

    if not allow_tracker_change and motion_mode(ref) != motion_mode(run):
        raise ValueError("Different motion_prior")
    # An adaptive run may select more keyframes and perform more total updates.
    budgets = ("init_steps", "keyframe_steps") if profile != "splatslam" else ("steps",)
    for key in (
        "unidepth",
        "weights",
        "seed",
        "tracking_steps",
        "mapping_steps",
        *budgets,
        "window",
        "max_points",
        "depth_loss_weight",
    ):
        if ref[key] != run[key]:
            raise ValueError(f"Different {key}")
    return dict(
        frames=len(times),
        reference_splatslam=ref["splatslam"],
        candidate_splatslam=run["splatslam"],
        reference_camera=ref.get("intrinsics_source"),
        candidate_camera=run.get("intrinsics_source"),
        reference=ref.get("depth_backend", "pytorch"),
        candidate=run.get("depth_backend", "pytorch"),
        **pose_differences(a, b),
        local_motion=local_motion(a, b, lag),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--allow-camera-change",
        action="store_true",
        help="Allow a different intrinsics policy with the same depth backend",
    )
    parser.add_argument(
        "--allow-tracker-change",
        action="store_true",
        help="Allow different SplatSLAM revisions or motion priors with the same depth backend",
    )
    parser.add_argument(
        "--lag", type=int, default=30, help="Local motion interval in replay frames (default 30)"
    )
    args = parser.parse_args()
    if args.lag < 1:
        parser.error("--lag must be positive")
    result = compare(
        args.reference,
        args.candidate,
        args.lag,
        allow_tracker_change=args.allow_tracker_change,
        allow_camera_change=args.allow_camera_change,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
