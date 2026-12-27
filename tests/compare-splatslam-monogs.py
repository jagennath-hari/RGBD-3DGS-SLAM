"""Compare complete SplatSLAM reports with standard MonoGS replay scores."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

# Full RGB rows, aligned poses, mutual RGB/depth matches at 10 ms and rounded GT duplicates.
COVERAGE = {
    "fr1-desk": (613, 613, 206, 0),
    "fr2-xyz": (3669, 3669, 2201, 8),
    "fr3-office": (2585, 2582, 2485, 0),
}


def read(path):
    return json.loads(path.read_text())


def values(name, sequence, trajectory, images, geometry, fps, memory):
    frames, aligned, pairs, duplicates = COVERAGE[sequence]
    for pose in (trajectory["online"], trajectory["final"]):
        if (
            pose["alignment"] != "SE(3)"
            or pose["max_gap_s"] != 0.1
            or pose["frames"] != frames
            or pose["matched"] != aligned
            or pose["rpe"]["30"]["pairs"] != aligned - 30
            or pose.get("duplicate_reference_rows", 0) != duplicates
        ):
            raise ValueError(f"{name} has incompatible pose coverage or alignment")
    if (
        images["run"] != name
        or images["stride"] != 1
        or images["evaluated"] != frames
        or images["frames"] != frames
    ):
        raise ValueError(f"{name} needs the full shared image evaluation")
    if (
        geometry["run"] != name
        or geometry.get("sequence", "fr3-office") != sequence
        or geometry["alignment"] != "SE(3)"
        or geometry["alignment_frames"] != aligned
        or geometry["rgb_frames"] != frames
        or geometry["stride"] != 1
        or geometry["matched"] != pairs
        or geometry["evaluated"] != pairs
        or not 0 <= geometry["max_time_delta_ms"] <= 10
        or (geometry["voxel_m"], geometry["grid_pixels"], geometry["min_views"]) != (0.02, 4, 3)
    ):
        raise ValueError(f"{name} needs the full shared geometry evaluation")
    pose = trajectory["online"]
    rpe = pose["rpe"]["30"]
    rgb, surface = images["mean"], geometry["surface"]
    result = {
        "ATE (cm) ↓": 100 * pose["ate_m"]["rmse"],
        "ARE (°) ↓": pose["are_deg"]["rmse"],
        "RPE (mm) ↓": 1000 * rpe["translation_m"]["rmse"],
        "RPE (°) ↓": rpe["rotation_deg"]["rmse"],
        "PSNR (dB) ↑": rgb["psnr_db"],
        "SSIM ↑": rgb["ssim"],
        "LPIPS ↓": rgb["lpips"],
        "Depth RMSE (cm) ↓": 100 * geometry["reference_camera"]["rmse_m"],
        "Depth coverage (%) ↑": 100 * geometry["reference_camera"]["coverage"],
        "Chamfer (cm) ↓": 100 * surface["chamfer_l1_m"],
        "F1 at 10 cm (%) ↑": 100 * surface["at_10cm"]["f_score"],
        "Loop FPS ↑": fps,
        "Sampled peak (MiB) ↓": memory,
    }
    if not all(math.isfinite(v) for v in result.values()) or min(fps, memory) <= 0:
        raise ValueError(f"{name} has invalid metrics")
    return result


def load_pair(report, scores):
    if report.is_dir():
        report = report / "evaluation/report.json"
    if (scores / "scores").is_dir():
        scores = scores / "scores"
    s = read(report)
    t = read(scores / "trajectory.json")
    i = read(scores / "images.json")
    # The first FR3 benchmark saved its geometry beside the scores directory.
    path = scores / "geometry.json"
    g = read(path if path.is_file() else scores.parent / "geometry.json")
    seq = s["sequence"]
    if seq not in COVERAGE or seq != t.get("sequence", "fr3-office"):
        raise ValueError("Expected the same supported sequence")
    settings_path = report.parent.parent / "metrics.json"
    settings = read(settings_path) if settings_path.is_file() else s
    # A stop request can arrive during the final frame. Counts alone cannot
    # distinguish that case from a normally completed run.
    if any(
        data.get("interrupted", False) is not False or data.get("partial", False) is not False
        for data in (s, settings, t, i, g)
    ):
        raise ValueError(f"{seq} needs complete runs without interruption")
    if s["profile"] != "splatslam-rgbd" or t["fixed_poses"] is not False:
        raise ValueError("Expected splatslam-rgbd and standard MonoGS")
    if s["frames"] != t["frames"] or s["frames"] != COVERAGE[seq][0] or s["gpu"] != t["gpu"]:
        raise ValueError(f"{seq} needs complete runs on the same GPU model")
    # In a complete archive we can also verify every timestamp. Portable score
    # bundles only retain the counts checked here and by the two evaluators.
    rows, times = report.parent.parent / "trajectory.jsonl", scores.parent / "timestamps.json"
    if rows.is_file() and times.is_file():
        with rows.open() as stream:
            stamps = [json.loads(row)["timestamp"] for row in stream]
        if len(stamps) != s["frames"] or stamps != read(times):
            raise ValueError(f"{seq} has mismatched RGB timestamps")
    if s["images"]["splatslam"] != s["splatslam"] or i["splatslam"] is not None:
        raise ValueError("Mismatched map revisions")
    sg = s["geometry"]
    if (
        sg["reference_camera"]["valid_sensor_pixels"]
        != g["reference_camera"]["valid_sensor_pixels"]
        or sg["surface"]["reference_voxels"] != g["surface"]["reference_voxels"]
    ):
        raise ValueError(f"{seq} has different reference geometry")
    a = values(
        s["run"], seq, s["trajectory"], s["images"], sg, s["fps"], s["sampled_device_peak_mib"]
    )
    b = values(i["run"], seq, t, i, g, t["frontend_fps"], t["peak_device_mib"])
    mode = settings.get("motion_mode", "unknown") or "off"
    source = f"{seq} | `{s['run']}` | `{i['run']}` | {s['gpu']} | {s.get('ros2', False)} | {mode}"
    return seq, (a, b, source)


def markdown(paths):
    runs = {}
    for pair in paths:
        seq, data = load_pair(*pair)
        if seq in runs:
            raise ValueError(f"Duplicate sequence {seq}")
        runs[seq] = data
    rows = [
        "Each cell gives SplatSLAM / MonoGS. The macro mean weights each sequence equally.",
        "Wins use unrounded values. Ties count for neither system.",
        "",
        "| Metric | " + " | ".join(runs) + " | Macro mean | Wins |",
        "| --- |" + " ---: |" * (len(runs) + 2),
    ]
    for metric in next(iter(runs.values()))[0]:
        pairs = [(a[metric], b[metric]) for a, b, _ in runs.values()]
        direction = 1 if metric.endswith("↑") else -1
        wins = sum(direction * (a - b) > 0 for a, b in pairs)
        losses = sum(direction * (a - b) < 0 for a, b in pairs)
        pairs.append(tuple(map(fmean, zip(*pairs))))
        digits = 4 if metric.startswith(("SSIM", "LPIPS")) else 2
        cells = [f"{a:.{digits}f} / {b:.{digits}f}" for a, b in pairs]
        rows.append(f"| {metric} | " + " | ".join(cells) + f" | {wins} / {losses} |")
    rows += [
        "",
        "Pose RMSE uses online estimates with rigid alignment and 30-frame relative errors.",
        "Images use the shared renderer at final poses. Depth RMSE uses only covered reference pixels.",
        "FPS compares the SplatSLAM mapping loop with the MonoGS frontend. Timing and",
        "sampled device memory depend on the full pipelines and concurrent workloads.",
        "",
        "| Sequence | SplatSLAM | MonoGS | GPU | SplatSLAM ROS 2 | Motion prior |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    return "\n".join(rows + [f"| {source} |" for _, _, source in runs.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        type=Path,
        metavar=("SPLATSLAM_RUN_OR_REPORT", "MONOGS_RUN_OR_SCORES"),
    )
    args = parser.parse_args()
    try:
        print(markdown(args.pair))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
