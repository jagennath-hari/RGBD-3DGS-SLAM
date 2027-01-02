"""Portable SplatSLAM map, camera trajectories and optional offline evaluation."""

import argparse
import filecmp
import json
import os
import signal
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


from . import audit, geometry, images, trajectory


def write_ply(path, model):
    """Preserve SH coefficients, raw opacity logits and logarithmic scales."""
    n = len(model["means"])
    rest = model["features_rest"]
    if rest.ndim != 3 or rest.shape[::2] != (n, 3) or not n:
        raise ValueError("Expected non-empty N x K x 3 SH coefficients")
    # The 3DGS PLY orders higher coefficients by channel, then basis.
    higher = rest.transpose(0, 2, 1).reshape(n, -1)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    for key, size in (("f_dc", 3), ("f_rest", higher.shape[1])):
        names.extend(f"{key}_{j}" for j in range(size))
    names.extend("opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split())
    q = model["quats"]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if (norm < 1e-12).any():
        raise ValueError("Invalid Gaussian rotation")
    fields = [
        model["means"],
        np.zeros((n, 3), np.float32),
        model["features_dc"],
        higher,
        model["opacities"],
        model["scales"],
        q / norm,
    ]
    values = np.column_stack(fields).astype("<f4", copy=False)
    if values.shape != (n, len(names)) or not np.isfinite(values).all():
        raise ValueError("Invalid Gaussian map")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header.extend(f"property float {key}" for key in names)
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        values.tofile(stream)


def write_tum(path, stamps, poses):
    quat = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    np.savetxt(path, np.column_stack([stamps, poses[:, :3, 3], quat]), fmt="%.12f")


def export(run, dest, report):
    import torch

    state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
    paths = {}
    for name in ("online", "final"):
        record = trajectory.load_run(run, final=name == "final", min_frames=1)
        _, times, poses = paths[name] = record
        write_tum(dest / f"trajectory-{name}.txt", times, poses)
    if (
        state["timestamp"] != times[-1]
        or state["step"] != report["steps"]
        or len(state["model"]["means"]) != report["gaussians"]
    ):
        raise ValueError("Map and trajectory do not match")
    fields = ("means", "features_dc", "features_rest", "opacities", "scales", "quats")
    write_ply(dest / "gaussians.ply", {k: state["model"][k].numpy() for k in fields})
    if "regions" in state:
        regions = {name: value.numpy() for name, value in state["regions"].items()}
        count = report["gaussians"]
        if any(regions[key].shape != (count,) for key in ("region_id", "support")):
            raise ValueError("Region IDs and Gaussian map do not match")
        # Older snapshots have only IDs, support and region prototypes.
        if "embedding" in regions or "feature_weight" in regions:
            if regions["embedding"].shape != (count, 64) or regions["feature_weight"].shape != (
                count,
            ):
                raise ValueError("Feature memory and Gaussian map do not match")
        np.savez(dest / "regions.npz", **regions)
    return paths


def plot(dest, paths, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for name, color in [("online", "#166494"), ("final", "#ba5110")]:
        _, _, poses = paths[name]
        if scores:
            poses = scores[name]["aligned"]
        for ax, (x, y) in zip(axes, [(0, 1), (0, 2)]):
            if scores and name == "online":
                ref = scores[name]["reference"]
                ax.plot(ref[:, x, 3], ref[:, y, 3], color="#252c31", label="Reference")
            ax.plot(
                poses[:, x, 3],
                poses[:, y, 3],
                color=color,
                label=name.capitalize(),
                linestyle="--" if name == "final" else "-",
                marker="o" if len(poses) == 1 else None,
            )
            ax.set(xlabel="X (m)", ylabel="YZ"[y - 1] + " (m)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle("SplatSLAM trajectories · " + ("rigid alignment" if scores else "map frame"))
    fig.savefig(dest / "trajectory.png", dpi=160)
    plt.close(fig)
    if scores:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5), constrained_layout=True)
        for name, arrays in scores.items():
            for ax, metric, label in zip(
                axes, ["ate_m", "are_deg"], ["Position (m)", "Rotation (°)"]
            ):
                ax.plot(
                    arrays["indices"],
                    arrays[metric],
                    label=name.capitalize(),
                    lw=1.1,
                    linestyle="--" if name == "final" else "-",
                )
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
        axes[0].legend()
        axes[1].set_xlabel("Input frame")
        fig.suptitle("SplatSLAM absolute pose errors")
        fig.savefig(dest / "errors.png", dpi=160)
        plt.close(fig)


def evaluate(run, dest, data, report, paths, stride, *, stop=lambda: False):
    import torch

    result = {
        key: report.get(key)
        for key in (
            "frames",
            "gaussians",
            "keyframes",
            "gpu",
            "sampled_device_peak_mib",
            "median_ms",
            "depth_backend",
            "depth_source",
            "intrinsics_source",
            "weights",
            "motion_mode",
            "tracking_steps",
            "revision",
            "start",
            "stride",
            "splatslam",
            "foundationgeo",
        )
    }
    result["ros2"] = report.get("ros2", False)
    for key in (
        "experiments",
        "experiment_counts",
        "display_exposure",
        "depth_scale",
        "depth_token_budget",
        "revisit",
        "splat_graph",
        "graph_counts",
        "graph_depth_scales",
        "wheel_odometry",
        "wheel_fusion",
        "wheel_depth",
        "wheel_offset",
        "wheel_motion_sources",
        "accelerometer",
        "wheel_tilt",
        "foundationgeo-trt_peak_allocated_mib",
        "depthmaster_peak_allocated_mib",
        "foundationgeo_peak_allocated_mib",
    ):
        if key in report:
            result[key] = report[key]
    if "semantics" in report:
        result["semantics"] = report["semantics"]
    result["profile"] = audit.replay_profile(report)
    if report["frames"] > 1:
        result.update(audit.replay_timing(paths["online"][1], report["mapping_seconds"]))
    result["run"] = run.name
    result["sequence"] = report.get("sequence", "fr3-office")
    result["fps"] = report["frames"] / report["mapping_seconds"]
    interrupted = report.get("interrupted", False)
    skipped, scores = {}, {}
    result.update(trajectory=None, geometry=None, images=None)
    gt = data / "groundtruth.txt"
    if stop():
        skipped["trajectory"] = "Evaluation interrupted"
    elif gt.is_file():
        summaries = {}
        try:
            for name, record in paths.items():
                summaries[name], scores[name] = trajectory.score_trajectory(*record, gt)
        except trajectory.InsufficientSupport as error:
            if not interrupted:
                raise
            scores.clear()
            skipped["trajectory"] = str(error)
        else:
            result["trajectory"] = summaries
    elif interrupted:
        skipped["trajectory"] = "No reference trajectory"
    if not stop():
        plot(dest, paths, scores)
    if stop():
        stamps = np.loadtxt(data / "rgb.txt", usecols=0, ndmin=1).tolist()
        rows = [{"timestamp": t} for t in paths["online"][1].tolist()]
        stamps = audit.validated_stamps(rows, report, stamps)
        total = len(stamps)
        skipped["images"] = "Evaluation interrupted before image scoring"
    else:
        with torch.no_grad():
            result["images"] = images.evaluate(run, data, stride, stop=stop)
        total = result["images"].get("total_frames", report["frames"])
        if result["images"].get("evaluation_interrupted"):
            skipped["images"] = "Evaluation interrupted during image scoring"
    if stop():
        skipped["geometry"] = "Evaluation interrupted before depth scoring"
    elif scores and (data / "depth.txt").is_file():
        with torch.no_grad():
            depth_scores = geometry.evaluate(run, data, stride, stop=stop)
        if "skipped" in depth_scores:
            skipped.update(depth_scores["skipped"])
        else:
            result["geometry"] = depth_scores
            if depth_scores.get("evaluation_interrupted"):
                skipped["surface"] = "Evaluation interrupted before completing surface scoring"
    elif interrupted:
        skipped["geometry"] = (
            "No matched trajectory for geometry alignment" if not scores else "No reference depth"
        )
    if interrupted or stop():
        result.update(audit.coverage_status(report["frames"], total, True))
    if stop():
        result.update(
            evaluation_interrupted=True,
            mapping_interrupted=interrupted,
            partial=True,
            mapped_frames=report["frames"],
        )
        print(
            "Evaluation interrupted. Saving available scores and exports.",
            file=sys.stderr,
            flush=True,
        )
    if skipped:
        result["skipped"] = skipped
    text = json.dumps(result, allow_nan=False, indent=2)
    (dest / "report.json").write_text(text + "\n")
    return text


def publish(dest, target):
    """Allow identical exports to be reused. Never replace existing files or links."""
    pending = []
    for path in sorted(dest.iterdir(), key=lambda path: path.name == "report.json"):
        output = target / path.name
        if output.is_symlink() or (
            output.exists()
            and (not output.is_file() or not filecmp.cmp(path, output, shallow=False))
        ):
            raise FileExistsError(
                f"Refusing to overwrite {output.name}. Select another --output DIR"
            )
        if not output.exists():
            pending.append((path, output))
    for path, output in pending:
        # The staging directory is inside the output mount. link() fails on concurrent writes.
        os.link(path, output)


def main():
    stopped = False

    def interrupt(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--export", action="store_true")
    args = parser.parse_args()
    target = Path(os.environ.get("SPLATSLAM_EVALUATION_DIR", "/evaluation"))
    report = json.loads((args.run / "metrics.json").read_text())
    with tempfile.TemporaryDirectory(dir=target) as temp:
        dest = Path(temp)
        paths = export(args.run, dest, report)
        if args.all:
            data = Path(os.environ.get("SPLATSLAM_DATA_DIR", "/data"))
            summary = evaluate(
                args.run, dest, data, report, paths, args.stride, stop=lambda: stopped
            )
        else:
            summary = json.dumps(dict(frames=report["frames"], gaussians=report["gaussians"]))
        publish(dest, target)
    print(summary)


if __name__ == "__main__":
    main()
