#!/usr/bin/env python3
"""Evaluate a completed SplatSLAM replay against a separate TUM trajectory offline."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class InsufficientSupport(ValueError):
    """A valid but short replay or reference cannot constrain this measurement."""


def load_run(run, *, final=False, min_frames=3):
    run = Path(run)
    metrics = json.loads((run / "metrics.json").read_text())
    if not isinstance(metrics, dict):
        raise ValueError("expected an object in metrics.json")
    frames = metrics.get("frames")
    start, stride = metrics.get("start", 0), metrics.get("stride", 1)
    if (
        type(frames) is not int
        or frames < min_frames
        or type(start) is not int
        or start < 0
        or type(stride) is not int
        or stride < 1
    ):
        raise ValueError(
            f"invalid frames, start or stride in metrics.json (need at least {min_frames} frames)"
        )
    times, poses = [], []
    rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    if final:
        audit = runpy.run_path(str(Path(__file__).with_name("verify-splatslam-replay.py")))
        rows, _ = audit["final_rows"](rows, metrics)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != i:
            raise ValueError(f"expected consecutive trajectory index {i}")
        stamp = row.get("timestamp")
        pose = np.asarray(row.get("world_from_cv"))
        if type(stamp) not in (int, float) or pose.shape != (4, 4) or pose.dtype.kind not in "fiu":
            raise ValueError(f"invalid timestamp or world_from_cv at index {i}")
        times.append(stamp)
        poses.append(pose)
    if len(times) != frames:
        raise ValueError(f"expected {frames} frames, found {len(times)}")
    times, poses = np.asarray(times, float), np.asarray(poses, float)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("trajectory timestamps must be finite and strictly increasing")
    rotations = poses[:, :3, :3]
    if (
        not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
        or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
    ):
        raise ValueError("world_from_cv must contain finite rigid poses with proper rotations")
    return start + stride * np.arange(frames), times, poses


def match_reference(groundtruth, timestamps, max_gap, *, metadata=None):
    data = np.loadtxt(groundtruth, ndmin=2)
    if data.size == 0:
        raise InsufficientSupport("no reference poses")
    if data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError("expected finite TUM rows with eight columns")
    # FR2 XYZ has repeated mocap times after rounding. Keep the last full
    # pose at each time so translation and quaternion use the same observation.
    delta = np.diff(data[:, 0])
    if (delta < 0).any():
        raise ValueError("ground truth timestamps must not decrease")
    if metadata is not None:
        metadata["duplicate_reference_rows"] = int(np.count_nonzero(delta == 0))
    data = data[np.r_[delta > 0, True]]
    if len(data) < 2:
        raise InsufficientSupport("need at least two distinct reference timestamps")
    times = data[:, 0]
    orientations = Rotation.from_quat(data[:, 4:])
    outside = (timestamps < times[0]) | (timestamps > times[-1])
    hi = np.searchsorted(times, timestamps).clip(1, len(times) - 1)
    lo = hi - 1
    interior = (times[lo] < timestamps) & (timestamps < times[hi])
    # Unix timestamps can round a span at the threshold up by one float step.
    tolerance = np.spacing(np.maximum(np.abs(times[hi]), np.abs(times[lo])))
    gaps = interior & (times[hi] - times[lo] > max_gap + tolerance)
    keep = ~(outside | gaps)
    query = timestamps[keep]
    if len(query) < 3:
        raise InsufficientSupport("need at least three matched frames for rigid alignment")
    reference = np.tile(np.eye(4), (len(query), 1, 1))
    reference[:, :3, :3] = Slerp(times, orientations)(query).as_matrix()
    for axis in range(3):
        reference[:, axis, 3] = np.interp(query, times, data[:, axis + 1])
    return keep, reference, int(outside.sum()), int(gaps.sum())


def rigid_transform(poses, reference):
    """Fit one proper rigid transform to camera centers, preserving metric scale."""
    x, y = poses[:, :3, 3], reference[:, :3, 3]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    u, s, vt = np.linalg.svd((x - mx).T @ (y - my))
    if s[1] <= np.finfo(float).eps * 3 * s[0]:
        raise InsufficientSupport("rigid alignment requires non-collinear camera centers")
    transform = np.eye(4)
    correction = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    transform[:3, :3] = vt.T @ correction @ u.T
    transform[:3, 3] = my - transform[:3, :3] @ mx
    return transform


def align(poses, reference):
    return rigid_transform(poses, reference) @ poses


def errors(estimated, reference):
    translation = np.linalg.norm(estimated[:, :3, 3] - reference[:, :3, 3], axis=1)
    delta = reference[:, :3, :3].transpose(0, 2, 1) @ estimated[:, :3, :3]
    return translation, np.degrees(Rotation.from_matrix(delta).magnitude())


def stats(values):
    return dict(
        rmse=float(np.sqrt(np.mean(values**2))),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        final=float(values[-1]),
    )


def relative_errors(indices, poses, reference, lag):
    # Pair original source frames so unmatched timestamps cannot shorten the lag.
    _, i, j = np.intersect1d(indices + lag, indices, return_indices=True)
    if not len(i):
        return dict(pairs=0, translation_m=None, rotation_deg=None)
    estimated_motion = np.linalg.solve(poses[i], poses[j])
    reference_motion = np.linalg.solve(reference[i], reference[j])
    translation, rotation = errors(estimated_motion, reference_motion)
    return dict(pairs=len(i), translation_m=stats(translation), rotation_deg=stats(rotation))


def evaluate(run, groundtruth, max_gap=0.1, lags=(1, 30), *, final=False):
    """Return JSON-compatible metrics and the matched samples for plotting."""
    metrics = json.loads((Path(run) / "metrics.json").read_text())
    if not isinstance(metrics, dict):
        raise ValueError("expected an object in metrics.json")
    interrupted = metrics.get("interrupted", False)
    if type(interrupted) is not bool:
        raise ValueError("Invalid interruption flag")
    record = load_run(run, final=final, min_frames=1 if interrupted else 3)
    status = {}
    if interrupted:
        audit = runpy.run_path(str(Path(__file__).with_name("verify-splatslam-replay.py")))
        stamps = np.loadtxt(Path(groundtruth).with_name("rgb.txt"), usecols=0, ndmin=1).tolist()
        rows = [{"timestamp": t} for t in record[1].tolist()]
        audit["matching_prefix"](rows, metrics, stamps)
        status = audit["coverage_status"](len(rows), len(stamps), True)
    if interrupted and not Path(groundtruth).is_file():
        report, arrays = (
            dict(frames=len(record[1]), skipped={"trajectory": "No reference trajectory"}),
            {},
        )
    else:
        try:
            report, arrays = score_trajectory(*record, groundtruth, max_gap, lags)
        except InsufficientSupport as error:
            if not interrupted:
                raise
            report, arrays = dict(frames=len(record[1]), skipped={"trajectory": str(error)}), {}
    report.update(status)
    report["poses"] = "final" if final else "online"
    return report, arrays


def score_trajectory(indices, times, poses, groundtruth, max_gap=0.1, lags=(1, 30)):
    """Use the same alignment and frame lags for each replay format."""
    lags = tuple(lags)
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be finite and positive")
    if any(type(lag) is not int or lag < 1 for lag in lags):
        raise ValueError("lags must be positive integers")
    metadata = {}
    keep, reference, outside, rejected = match_reference(
        groundtruth, times, max_gap, metadata=metadata
    )
    indices = indices[keep]
    aligned = align(poses[keep], reference)
    ate, are = errors(aligned, reference)
    report = dict(
        **metadata,
        frames=len(times),
        matched=len(indices),
        outside_range=outside,
        gap_rejected=rejected,
        max_gap_s=max_gap,
        alignment="SE(3)",
        ate_m=stats(ate),
        are_deg=stats(are),
        rpe={str(lag): relative_errors(indices, aligned, reference, lag) for lag in lags},
    )
    arrays = dict(
        indices=indices,
        timestamps=times[keep],
        aligned=aligned,
        reference=reference,
        ate_m=ate,
        are_deg=are,
    )
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with trajectory.jsonl and metrics.json")
    parser.add_argument("groundtruth", type=Path, help="TUM groundtruth.txt")
    parser.add_argument(
        "--final", action="store_true", help="apply all saved keyframe updates before scoring"
    )
    parser.add_argument(
        "--max-gap",
        type=float,
        default=0.1,
        help="maximum interpolation span in seconds (default 0.1)",
    )
    parser.add_argument(
        "--lags",
        type=int,
        nargs="+",
        default=[1, 30],
        help="RPE lags in source frames (default 1 30)",
    )
    args = parser.parse_args()
    try:
        report, _ = evaluate(args.run, args.groundtruth, args.max_gap, args.lags, final=args.final)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
