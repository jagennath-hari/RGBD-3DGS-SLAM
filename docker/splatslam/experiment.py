"""Consume live UniDepthV2 predictions and evaluate the reloaded map on the next view."""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scene import Odometry, make_view
from stream import K, WEIGHTS, read_frame


def check_renderer():
    from gsplat.project_gaussians import project_gaussians
    from gsplat.rasterize import rasterize_gaussians
    from nerfstudio.models.splatfacto import projection_matrix

    means = torch.tensor([[0.1, 0.2, 2.0]], device="cuda", requires_grad=True)
    projected = project_gaussians(
        means,
        torch.full_like(means, 0.1),
        1,
        means.new_tensor([[1, 0, 0, 0]]),
        torch.eye(4, device="cuda")[:3],
        projection_matrix(0.001, 1000, math.pi / 2, math.pi / 2, "cuda"),
        16.0,
        16.0,
        16.0,
        16.0,
        32,
        32,
        (2, 2, 1),
    )
    rgb = rasterize_gaussians(
        *projected[:5],
        torch.ones_like(means),
        means.new_tensor([[0.8]]),
        32,
        32,
        background=means.new_zeros(3),
    )
    rgb.sum().backward()
    if not torch.isfinite(rgb).all() or rgb.max() <= 0:
        raise RuntimeError("gsplat produced an invalid image")
    if means.grad is None or not torch.isfinite(means.grad).all() or means.grad.norm() == 0:
        raise RuntimeError("Expected finite, nonzero gradients for Gaussian positions")


def evaluate_depth(outputs, batch, run):
    target = batch["depth_image"].to(outputs["depth"])
    prediction = outputs["depth"]
    observed = torch.isfinite(target) & (target > 0)
    covered = (outputs["accumulation"] >= 0.5) & torch.isfinite(prediction) & (prediction > 0)
    valid = observed & covered
    if valid.shape != target.shape or not valid.any():
        raise RuntimeError("No valid registered depth pixels for evaluation")
    residual = prediction[valid] - target[valid]
    # Store raw metres separately from the shared-scale visualization.
    rendered = torch.where(covered, prediction, 0)
    np.save(run / "held-out-depth-m.npy", rendered[..., 0].cpu().numpy(), allow_pickle=False)
    pair = torch.cat((torch.where(observed, target, 0), rendered), dim=1)
    Image.fromarray((pair[..., 0].clamp(0, 5) * 51).byte().cpu().numpy()).save(
        run / "held-out-depth.png"
    )
    return {
        "unidepth_agreement_rmse_m": residual.square().mean().sqrt().item(),
        "unidepth_agreement_mae_m": residual.abs().mean().item(),
        "depth_coverage": (valid.sum() / observed.sum()).item(),
        "depth_pixels": valid.sum().item(),
    }


def save_map(mapper, entry, run):
    # Publish each completed update atomically so a reader never sees a partial map.
    temporary = run / "map.tmp"
    torch.save(
        {
            "model": mapper.model.state_dict(),
            "step": mapper.step,
            "intrinsics": K.tolist(),
            "timestamp": entry["timestamp"],
            "world_from_cv": entry["world_from_cv"],
        },
        temporary,
    )
    temporary.replace(run / "map.pt")


@torch.no_grad()
def evaluate(mapper, camera, batch, run):
    state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
    model = mapper.model
    model.load_state_dict(state["model"])
    model.step_cb(state["step"] - 1)
    outputs = model.eval()(camera)
    metrics, images = model.get_image_metrics_and_images(outputs, batch)
    metrics.update(evaluate_depth(outputs, batch, run))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Invalid next-view metrics: {metrics}")
    comparison = images["img"].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(comparison).save(run / "held-out.png")
    return metrics


def train(args, run, report):
    import cv2
    from gaussian_splatting_slam.online import OnlineMapper

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cv2.setRNGSeed(42)
    mapper = OnlineMapper()
    odometry = Odometry()
    report.update(
        seed=42,
        frames=args.frames,
        start=args.start,
        stride=args.stride,
        depth_source="UniDepthV2 vitl14",
        weights=WEIGHTS,
        intrinsics=K.tolist(),
        pose_source="forward-backward LK + PnP RANSAC",
        depth_loss_weight=mapper.config.pipeline.model.depth_loss_weight,
        window=mapper.window.maxlen,
        max_points=mapper.max_points,
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    peak = 0
    with (run / "trajectory.jsonl").open("w") as log:
        for i in range(args.frames + 1):
            stamp, rgb, depth, allocated, inference_used = read_frame(sys.stdin.buffer)
            pose, inliers = odometry.update(stamp, rgb, depth)
            camera, batch = make_view(pose, rgb, depth)
            entry = dict(index=i, timestamp=stamp, world_from_cv=pose.tolist(), inliers=inliers)
            if i == args.frames:
                entry["role"] = "evaluation"
                report["steps"] = mapper.step
                report["gaussians"] = mapper.model.num_points
                report["held_out"] = evaluate(mapper, camera, batch, run)
            else:
                entry["role"] = "mapping"
                iterations = args.steps // args.frames + int(i < args.steps % args.frames)
                entry.update(mapper.update(camera, batch, iterations))
                save_map(mapper, entry, run)
                report["mapping_seconds"] = time.perf_counter() - start
                print(
                    f"Frame {i}: {inliers} PnP inliers, {entry['gaussians']} Gaussians, "
                    f"step {mapper.step}, weighted depth loss {entry['weighted_depth_loss']:.5f}"
                )
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            free, total = torch.cuda.mem_get_info()
            peak = max(peak, inference_used, total - free)
            report["unidepth_peak_allocated_mib"] = allocated / 2**20
    report["mapper_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    report["sampled_device_peak_mib"] = peak / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--start", type=int, default=60)
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()
    if args.frames < 1 or args.steps < args.frames:
        parser.error("Each mapping frame requires at least one update")
    Path.home().mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA Container Toolkit and the selected GPU.")
    if args.check:
        subprocess.run(
            ["ns-train", "gaussian_splatting_slam_rgbd", "--help"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(["python", "checks.py"], check=True)
        check_renderer()
        print("RGB-D mapping checks passed")
        return
    report = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "nvcc": Path("/opt/venv/nvcc-version").read_text().splitlines()[-1],
        "packages": {p: version(p) for p in ("torch", "torchvision", "nerfstudio", "gsplat")},
        "splatslam": os.environ["SPLATSLAM_REVISION"],
        "unidepth": os.environ["UNIDEPTH_REVISION"],
    }
    run = Path(tempfile.mkdtemp(prefix="fr3-online-", dir="/output"))
    print(f"Starting online mapping in {run}")
    with (run / "packages.txt").open("w") as packages:
        subprocess.run(["pip", "freeze", "--all"], check=True, stdout=packages)
    train(args, run, report)
    summary = json.dumps(report, allow_nan=False, indent=2)
    (run / "metrics.json").write_text(summary + "\n")
    print(summary, f"\nResults in {run}")


if __name__ == "__main__":
    main()
