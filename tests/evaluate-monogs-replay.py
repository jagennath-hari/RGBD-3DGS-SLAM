"""Score the recorded MonoGS poses and telemetry after the RGB-only run exits."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

keyframe = runpy.run_path(str(Path(__file__).with_name("compare-monogs-keyframes.py")))
trajectory = keyframe["trajectory"]


def load_estimates(run, dataset):
    stamps = np.asarray(json.loads((run / "timestamps.json").read_text()), dtype=float)
    recorded = json.loads((run / "estimates.json").read_text())
    n = recorded["frames"]
    if (
        stamps.shape != (n,)
        or not np.array_equal(stamps, np.loadtxt(dataset / "rgb.txt", usecols=0))
        or not np.isfinite(stamps).all()
        or np.any(np.diff(stamps) <= 0)
    ):
        raise ValueError("expected every RGB timestamp exactly once in order")
    kfs = np.asarray(recorded["keyframes"])
    if (
        kfs.ndim != 1
        or kfs.dtype.kind != "i"
        or len(kfs) == 0
        or kfs[0] != 0
        or kfs[-1] >= n
        or np.any(np.diff(kfs) <= 0)
    ):
        raise ValueError("invalid keyframe list")
    poses = {}
    for name in ("online", "final"):
        p = np.asarray(recorded[name], dtype=float)
        if (
            p.shape != (n, 4, 4)
            or not np.isfinite(p).all()
            or not np.allclose(p[:, 3], [0, 0, 0, 1])
            or not np.allclose(p[0], np.eye(4))
        ):
            raise ValueError(f"invalid {name} trajectory or non-identity start")
        poses[name] = keyframe["rigid_poses"](p)
    changed = np.flatnonzero(np.any(poses["online"] != poses["final"], axis=(1, 2)))
    if len(np.setdiff1d(changed, kfs)) or (recorded["fixed_poses"] and changed.size):
        raise ValueError("unexpected backend pose changes")
    return recorded, stamps, poses, len(changed)


def telemetry(run, n):
    # Each publication appends a partial snapshot. Retain the last per frame.
    rows = np.genfromtxt(run / "metrics.csv", delimiter=",", names=True)
    end = np.r_[np.flatnonzero(np.diff(rows["frame_idx"])), len(rows) - 1]
    if not np.array_equal(rows["frame_idx"][end], np.arange(n)):
        raise ValueError("incomplete telemetry")
    gpu = np.loadtxt(run / "gpu.csv", delimiter=",", usecols=1, ndmin=1)
    return dict(
        median_data_ms=float(np.median(rows["data_ms"][end[1:]])),
        median_tracking_ms=float(np.median(rows["tracking_ms"][end[1:]])),
        initial_device_mib=int(gpu[0]),
        peak_device_mib=int(gpu.max()),
    )


def evaluate(run, dataset, manifest=None):
    info, times, poses, changed = load_estimates(run, dataset)
    n = len(times)
    expected = {f"depth_data_{i}.npy" for i in range(n)}
    if {p.name for p in (run / "neural_depth").glob("*.npy")} != expected:
        raise ValueError("expected one fresh depth prediction per frame")
    report = {
        k: info[k]
        for k in (
            "frames",
            "gpu",
            "gaussians",
            "intrinsics",
            "fixed_poses",
            "elapsed_seconds",
            "frontend_seconds",
        )
    }
    report.update(
        sequence=info.get("sequence", "fr3-office"),
        keyframes=len(info["keyframes"]),
        revised_keyframes=changed,
        frontend_fps=n / info["frontend_seconds"],
        elapsed_fps=n / info["elapsed_seconds"],
        **telemetry(run, n),
    )
    truth = dataset / "groundtruth.txt"
    for name, p in poses.items():
        report[name], _ = trajectory["score_trajectory"](np.arange(n), times, p, truth)
    if manifest:
        indices = np.asarray(json.loads(manifest.read_text())["rgb_indices"])
        if (
            indices.ndim != 1
            or indices.dtype.kind != "i"
            or len(indices) < 3
            or indices[0] < 0
            or indices[-1] >= n
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError("invalid comparison indices")
        keep, reference, _, _ = trajectory["match_reference"](truth, times[indices], 0.1)
        report["comparison_views"] = dict(
            total=len(indices),
            matched=int(keep.sum()),
            **keyframe["score"](poses["final"][indices], keep, reference),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--keyframes", type=Path, help="optional common RGB index manifest")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run, args.dataset, args.keyframes), indent=2, allow_nan=False))
