"""Evaluate a saved map at its recorded cameras using the common Splatfacto renderer."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import audit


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
    selected = audit.validated_stamps(rows, report, list(images))
    return {stamp: images[stamp] for stamp in selected}


def load_map(run, dataset):
    import torch
    from gaussian_splatting_slam.online import OnlineMapper

    report = json.loads((run / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    rows, _ = audit.final_rows(rows, report)
    images = rgb_index(dataset, rows, report)
    state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
    if state["timestamp"] != rows[-1]["timestamp"] or state["step"] != report["steps"]:
        raise ValueError("Expected a matching final map")
    mapper = OnlineMapper()
    points = state["model"]["means"]
    mapper.initialize(points, torch.zeros_like(points, dtype=torch.uint8))
    model = mapper.model
    model.load_state_dict(state["model"])
    if "geometry_logits" in state:
        logits = state["geometry_logits"]
        if logits.shape != model.opacities.shape or not torch.isfinite(logits).all():
            raise ValueError("Invalid geometry opacity")
        model.geometry_logits = logits.to(model.means)
    if {"quadratic-sh", "adaptive-sh"}.intersection(report.get("experiments", ())):
        model.config.sh_degree_interval = 1
    model.step_cb(state["step"] - 1)
    model.eval()
    return model, rows, images, report


def evaluate(run, dataset, stride, *, stop=lambda: False):
    import torch
    from scene import make_view

    model, rows, images, report = load_map(run, dataset)
    indices = range(len(rows))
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
        run=run.name,
        splatslam=report["splatslam"],
        reconstructed_intrinsics=None,  # Preserve the saved report schema.
        frames=len(rows),
        evaluated=len(scores),
        stride=stride,
        mean=dict(zip(keys, scores.mean(0))) if len(scores) else None,
        median=dict(zip(keys, np.median(scores, axis=0))) if len(scores) else None,
        last=dict(zip(keys, scores[-1])) if len(scores) else None,
    )
    if report.get("interrupted"):
        result.update(audit.coverage_status(len(rows), len(images), True))
    if len(scores) < len(selected):
        result.update(evaluation_interrupted=True, partial=True, target=len(selected))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("/data"))
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stride <= 0:
        parser.error("--stride must be positive")
    import torch

    with torch.no_grad():
        results = evaluate(args.run, args.dataset, args.stride)
    print(json.dumps(results, indent=2, allow_nan=False))
