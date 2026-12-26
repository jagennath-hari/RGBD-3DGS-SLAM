"""Exercise the pinned SplatSLAM plugin, then reload and evaluate its checkpoint."""

import argparse
import json
import math
import os
import random
import subprocess
import tempfile
import time
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scene import prepare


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


@torch.no_grad()
def evaluate(config, checkpoint, run):
    state = torch.load(checkpoint, map_location="cpu")
    pipeline = config.pipeline.setup(device="cuda:0", test_mode="test")
    pipeline.load_pipeline(state["pipeline"], state["step"])
    pipeline.eval()
    camera, batch = pipeline.datamanager.next_eval(state["step"])
    outputs = pipeline.model(camera)
    metrics, images = pipeline.model.get_image_metrics_and_images(outputs, batch)
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Invalid held-out metrics: {metrics}")
    comparison = images["img"].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(comparison).save(run / "held-out.png")
    return metrics


def train(steps, run, report):
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.plugins.registry import discover_methods

    class CheckedTrainer(Trainer):
        def train_iteration(self, step):
            result = super().train_iteration(step)
            loss = result[0].item()
            if not math.isfinite(loss):
                raise RuntimeError(f"Invalid training loss at step {step}")
            if step % 10 == 0 or step == steps - 1:
                free, total = torch.cuda.mem_get_info()
                report["sampled_device_peak_mib"] = max(
                    report.get("sampled_device_peak_mib", 0), (total - free) / 2**20
                )
            if step == 0:
                report["first_loss"] = loss
                if torch.equal(self.pipeline.model.means.detach(), initial):
                    raise RuntimeError("Gaussian centers did not change after one update")
            report["last_loss"] = loss
            return result

    cfg = deepcopy(discover_methods()[0]["gaussian_splatting_slam"])
    cfg.output_dir = run
    cfg.experiment_name = "fr3"
    cfg.timestamp = "baseline"
    cfg.data = cfg.pipeline.datamanager.data = run / "scene"
    cfg.max_num_iterations = steps
    cfg.vis = "tensorboard"
    cfg.viewer.quit_on_train_completion = True
    cfg.save_config()
    report["seed"] = cfg.machine.seed
    random.seed(cfg.machine.seed)
    np.random.seed(cfg.machine.seed)
    torch.manual_seed(cfg.machine.seed)
    trainer = CheckedTrainer(config=cfg)
    trainer.setup()
    initial = trainer.pipeline.model.means.detach().clone()
    if len(initial) != report["seed_points"]:
        raise RuntimeError("The sparse point cloud was not used for initialization")
    torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    report["train_seconds"] = time.perf_counter() - start
    model = trainer.pipeline.model
    if torch.count_nonzero(model.tracker.pose_adjustment):
        raise RuntimeError("Expected fixed camera poses in the original method")
    report["gaussians"] = len(model.means)
    checkpoint = trainer.checkpoint_dir / f"step-{steps - 1:09d}.ckpt"
    report["checkpoint"] = str(checkpoint.relative_to(run))
    report["train_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    report["train_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    del trainer, model
    report["held_out"] = evaluate(cfg, checkpoint, run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    Path.home().mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA Container Toolkit and the selected GPU.")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "nvcc": Path("/opt/venv/nvcc-version").read_text().splitlines()[-1],
        "packages": {p: version(p) for p in ("torch", "torchvision", "nerfstudio", "gsplat")},
        "splatslam": os.environ["SPLATSLAM_REVISION"],
    }
    print(report)
    start = time.perf_counter()
    if args.check:
        print("Checking Nerfstudio method discovery and prebuilt gsplat kernels.")
        subprocess.run(
            ["ns-train", "gaussian_splatting_slam", "--help"], check=True, stdout=subprocess.DEVNULL
        )
    check_renderer()
    report["renderer_check_seconds"] = time.perf_counter() - start
    print(f"gsplat CUDA forward and backward passed in {report['renderer_check_seconds']:.2f} s")
    if args.check:
        return

    run = Path(tempfile.mkdtemp(prefix="fr3-", dir="/output"))
    print(f"Preparing {run}")
    report["steps"] = args.steps
    with (run / "packages.txt").open("w") as packages:
        subprocess.run(["pip", "freeze", "--all"], check=True, stdout=packages)
    report["seed_points"] = prepare(Path("/data"), run / "scene")
    torch.cuda.reset_peak_memory_stats()
    train(args.steps, run, report)
    summary = json.dumps(report, allow_nan=False, indent=2)
    (run / "metrics.json").write_text(summary + "\n")
    print(summary, f"\nResults in {run}")


if __name__ == "__main__":
    main()
