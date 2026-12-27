"""Evaluate a saved map at its recorded cameras using the common Splatfacto renderer."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from gaussian_splatting_slam.online import OnlineMapper
from PIL import Image
from scene import make_view

audit = runpy.run_path(str(Path(__file__).with_name("verify-splatslam-replay.py")))


def rgb_index(dataset, rows, report):
    images = {}
    for line in (dataset / "rgb.txt").read_text().splitlines():
        row = line.partition("#")[0].strip()
        if row:
            stamp, name = row.split()
            if Path(name).parent != Path("rgb"):
                raise ValueError("Expected an RGB path")
            stamp = float(stamp)
            if stamp in images:
                raise ValueError("Duplicate RGB timestamp")
            images[stamp] = name
    audit["matching_prefix"](rows, report, list(images))
    return images


def monogs_map(path):
    """Read MonoGS's binary degree-zero PLY. Parameters use the same raw units."""
    columns = (
        "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    ).split()
    with path.open("rb") as stream:

        def line():
            return stream.readline().decode("ascii").strip()

        if line() != "ply" or line() != "format binary_little_endian 1.0":
            raise ValueError("Expected MonoGS binary little endian PLY")
        element = line().split()
        if element[:2] != ["element", "vertex"] or len(element) != 3:
            raise ValueError("Expected a vertex table")
        count = int(element[2])
        if any(line() != f"property float {key}" for key in columns) or line() != "end_header":
            raise ValueError("Expected the degree-zero MonoGS layout")
        data = np.fromfile(stream, dtype="<f4").reshape(count, len(columns))
    if not np.isfinite(data).all():
        raise ValueError("Non-finite map")
    params = torch.from_numpy(data)
    mapper = OnlineMapper()
    mapper.initialize(params[:, :3].contiguous(), torch.zeros((count, 3), dtype=torch.uint8))
    model = mapper.model
    model.features_dc.copy_(params[:, 6:9])
    model.features_rest.zero_()
    model.opacities.copy_(params[:, 9:10])
    model.scales.copy_(params[:, 10:13])
    model.quats.copy_(params[:, 13:17])
    model.step_cb(0)
    return model


@torch.no_grad()
def load_map(run, dataset, keyframes=None, monogs_ply=None):
    k = None
    replay = (run / "estimates.json").is_file()
    if replay:
        if monogs_ply:
            raise ValueError("MonoGS replays already include their own final PLY")
        report = json.loads((run / "estimates.json").read_text())
        if report.get("interrupted"):
            raise ValueError("Expected a complete MonoGS replay")
        timestamps = json.loads((run / "timestamps.json").read_text())
        matrix = np.asarray(report["intrinsics"])
        intrinsic = matrix[[0, 1, 0, 1], [0, 1, 2, 2]].tolist()
        rows = [
            dict(timestamp=t, world_from_cv=pose, intrinsics=intrinsic)
            for t, pose in zip(timestamps, report["final"], strict=True)
        ]
    else:
        report = json.loads((run / "metrics.json").read_text())
        rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
        # Match MonoGS final-camera scoring. Preserve raw map color for both systems.
        rows, _ = audit["final_rows"](rows, report)
    images = rgb_index(dataset, rows, report)
    indices = range(len(rows))
    if keyframes:
        manifest = json.loads(keyframes.read_text())
        indices = manifest["rgb_indices"]
        if (
            not indices
            or sorted(set(indices)) != indices
            or indices[0] < 0
            or indices[-1] >= len(rows)
        ):
            raise ValueError("Expected ordered, unique keyframes within the RGB sequence")
    if replay:
        model = monogs_map(run / "point_cloud/final/point_cloud.ply")
        if len(model.means) != report["gaussians"]:
            raise ValueError("MonoGS map size differs from the replay")
    elif monogs_ply:
        if not keyframes or len(manifest["monogs_poses"]) != len(indices):
            raise ValueError("Expected one MonoGS pose per keyframe")
        # The historical run didn't archive its fixed K. Reproduce the five-frame
        # calibration from UniDepth predictions on the same initial RGB frames.
        if report.get("depth_backend", "pytorch") != "pytorch":
            raise ValueError("Provide the PyTorch UniDepthV2 replay for MonoGS calibration")
        k = np.mean([row["intrinsics"] for row in rows[:5]], axis=0, dtype=np.float32).tolist()
        for index, pose in zip(indices, manifest["monogs_poses"]):
            rows[index].update(world_from_cv=pose, intrinsics=k)
        model = monogs_map(monogs_ply)
    else:
        state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
        if state["timestamp"] != rows[-1]["timestamp"] or state["step"] != report["steps"]:
            raise ValueError("Expected a matching final map")
        mapper = OnlineMapper()
        points = state["model"]["means"]
        mapper.initialize(points, torch.zeros_like(points, dtype=torch.uint8))
        model = mapper.model
        model.load_state_dict(state["model"])
        model.step_cb(state["step"] - 1)
    model.eval()
    return model, rows, images, indices, report, k


@torch.no_grad()
def evaluate(run, dataset, stride, keyframes=None, monogs_ply=None, *, stop=lambda: False):
    model, rows, images, indices, report, k = load_map(run, dataset, keyframes, monogs_ply)
    replay = (run / "estimates.json").is_file()
    scores = []
    selected = sorted(set(indices[::stride]) | {indices[-1]})
    for index in selected:
        if stop():
            break
        row = rows[index]
        with Image.open(dataset / images[row["timestamp"]]) as image:
            rgb = np.array(image.convert("RGB"))
        batch = {"image": torch.from_numpy(rgb).cuda()}
        pose = torch.tensor(row["world_from_cv"], device="cuda", dtype=torch.float32)
        outputs = model(make_view(pose, row["intrinsics"], batch))
        # Use the same per-image metrics as the launcher's final reload check.
        metrics, _ = model.get_image_metrics_and_images(outputs, batch)
        if "accumulation" in outputs:
            coverage = (outputs["accumulation"] >= 0.5).float().mean().item()
        else:
            coverage = 0.0
        scores.append([metrics["psnr"], metrics["ssim"], metrics["lpips"], coverage])
        if len(scores) % 50 == 0 and len(scores) < len(selected):
            print(f"Images scored {len(scores)}/{len(selected)}", file=sys.stderr, flush=True)
    print(f"Images scored {len(scores)}/{len(selected)}", file=sys.stderr, flush=True)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite reconstruction metric")
    keys = ("psnr_db", "ssim", "lpips", "coverage")
    result = dict(
        run="MonoGS" if monogs_ply else run.name,
        splatslam=None if monogs_ply or replay else report["splatslam"],
        reconstructed_intrinsics=k if monogs_ply else None,
        frames=len(rows),
        evaluated=len(scores),
        stride=stride,
        mean=dict(zip(keys, scores.mean(0))) if len(scores) else None,
        median=dict(zip(keys, np.median(scores, axis=0))) if len(scores) else None,
        last=dict(zip(keys, scores[-1])) if len(scores) else None,
    )
    if report.get("interrupted"):
        result.update(audit["coverage_status"](len(rows), len(images), True))
    if len(scores) < len(selected):
        result.update(evaluation_interrupted=True, partial=True, target=len(selected))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("/data"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--keyframes", type=Path)
    parser.add_argument("--monogs-ply", type=Path)
    args = parser.parse_args()
    if args.stride <= 0:
        parser.error("--stride must be positive")
    results = evaluate(args.run, args.dataset, args.stride, args.keyframes, args.monogs_ply)
    print(json.dumps(results, indent=2, allow_nan=False))
