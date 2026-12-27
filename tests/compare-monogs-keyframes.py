#!/usr/bin/env python3
"""Compare MonoGS and SplatSLAM poses offline at the same TUM RGB keyframes."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

trajectory = runpy.run_path(str(Path(__file__).with_name("evaluate-splatslam-trajectory.py")))


def associate(dataset, truth):
    """Reproduce MonoGS/utils/dataset.py TUMParser, including strict cutoffs and ties."""
    rgb = np.loadtxt(dataset / "rgb.txt", usecols=0, ndmin=1)
    depth = np.loadtxt(dataset / "depth.txt", usecols=0, ndmin=1)
    pairs = []
    for i, t in enumerate(rgb):
        j = np.argmin(np.abs(depth - t))
        k = np.argmin(np.abs(truth[:, 0] - t))
        if abs(depth[j] - t) < 0.08 and abs(truth[k, 0] - t) < 0.08:
            if not pairs or t - rgb[pairs[-1][0]] > 1 / 32:
                pairs.append((i, k))
    if not pairs:
        raise ValueError("no associated TUM frames")
    return rgb, np.asarray(pairs)


def load_keyframes(run, dataset, groundtruth):
    truth = np.loadtxt(groundtruth, ndmin=2)
    if truth.shape[1] != 8 or not np.isfinite(truth).all():
        raise ValueError("expected eight finite columns in the TUM trajectory")
    rgb, pairs = associate(dataset, truth)
    data = json.loads((run / "plot/trj_final.json").read_text())
    ids = np.asarray(data["trj_id"])
    if (
        ids.ndim != 1
        or ids.dtype.kind != "i"
        or len(ids) < 3
        or ids[0] < 0
        or ids[-1] >= len(pairs)
        or (np.diff(ids) <= 0).any()
    ):
        raise ValueError("invalid MonoGS keyframe IDs")
    indices, k = pairs[ids].T
    reference = np.tile(np.eye(4), (len(ids), 1, 1))
    reference[:, :3, :3] = Rotation.from_quat(truth[k, 4:]).as_matrix()
    reference[:, :3, 3] = truth[k, 1:4]
    saved = np.asarray(data["trj_gt"], dtype=float)
    if saved.shape != reference.shape or not np.allclose(saved, reference, rtol=0, atol=1e-6):
        raise ValueError("MonoGS trj_gt does not match the reconstructed TUM associations")
    poses = np.asarray(data["trj_est"], dtype=float)
    if (
        poses.shape != reference.shape
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("invalid MonoGS trj_est")
    return indices, rgb[indices], poses, len(pairs)


def rigid_poses(poses):
    # MonoGS exports slightly nonorthogonal rotations. Use the nearest proper
    # rotation for angular and relative errors, leaving metric centers unchanged.
    poses = poses.copy()
    u, singular, vt = np.linalg.svd(poses[:, :3, :3])
    if np.any(np.linalg.det(u @ vt) < 0) or np.max(abs(singular - 1)) > 0.01:
        raise ValueError("invalid camera rotation")
    poses[:, :3, :3] = u @ vt
    return poses


def score(poses, keep, reference):
    poses = rigid_poses(poses)
    aligned = trajectory["align"](poses[keep], reference)
    ate, are = trajectory["errors"](aligned, reference)
    return dict(
        ate_m=trajectory["stats"](ate),
        are_deg=trajectory["stats"](are),
        consecutive_keyframe_rpe=trajectory["relative_errors"](
            np.flatnonzero(keep), aligned, reference, 1
        ),
    )


def compare(monogs_run, dataset, runs, export=None):
    groundtruth = dataset / "groundtruth.txt"
    if not groundtruth.is_file():
        groundtruth = dataset / "pose.txt"
    indices, times, poses, count = load_keyframes(monogs_run, dataset, groundtruth)
    keep, reference, outside, gaps = trajectory["match_reference"](groundtruth, times, 0.1)
    results = {str(monogs_run): score(poses, keep, reference)}
    for run in runs:
        source, timestamps, estimates = trajectory["load_run"](run)
        rows = np.searchsorted(source, indices)
        if (
            np.any(rows >= len(source))
            or not np.array_equal(source[rows], indices)
            or not np.array_equal(timestamps[rows], times)
        ):
            raise ValueError(f"{run} does not cover all MonoGS keyframe indices and timestamps")
        results[str(run)] = score(estimates[rows], keep, reference)
    if export:
        manifest = dict(rgb_indices=indices.tolist(), monogs_poses=poses.tolist())
        export.write_text(json.dumps(manifest, allow_nan=False) + "\n")
    return dict(
        associated_frames=count,
        keyframes=len(indices),
        matched=int(keep.sum()),
        outside_range=outside,
        gap_rejected=gaps,
        alignment="SE(3)",
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monogs_run", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("splatslam_run", nargs="+", type=Path)
    parser.add_argument(
        "--export", type=Path, help="export all RGB indices and raw MonoGS estimates"
    )
    args = parser.parse_args()
    try:
        result = compare(args.monogs_run, args.dataset_dir, args.splatslam_run, args.export)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
