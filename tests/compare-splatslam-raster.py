"""Compare gsplat 0.1.3 and tracking CUDA on identical final-map projections.

Run in the SplatSLAM mapper image. This measures forward renderer agreement
at saved estimated poses, independent of tracking and mapping updates.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.raster_tracking import FrozenMap
from gaussian_splatting_slam.tracking_raster import rasterize
from gsplat.project_gaussians import project_gaussians
from gsplat.rasterize import rasterize_gaussians

# The mapper image ships the stream module beside its entry point.
from stream import HEIGHT, WIDTH, validate_intrinsics  # noqa: E402


class Differences:
    """Pool equally weighted samples across all compared views."""

    def __init__(self):
        self.count = 0
        self.squared = 0.0
        self.maximum = 0.0

    def add(self, delta):
        if delta.numel():
            self.count += delta.numel()
            self.squared += delta.double().square().sum().item()
            self.maximum = max(self.maximum, delta.abs().max().item())

    def report(self):
        return dict(
            samples=self.count,
            rms=math.sqrt(self.squared / self.count) if self.count else None,
            max_abs=self.maximum if self.count else None,
        )


def render_pair(scene):
    # The identity pose increment leaves both centers and orientations unchanged.
    xy, z, radii, conics, hits, _ = project_gaussians(
        scene.means, scene.scales, 1, scene.quats, *scene.projection
    )
    # Legacy gsplat sizes its tile table by intersection count. It must have
    # room for all 20 x 15 tiles of the tracking image, including empty tiles.
    tiles = ((scene.h + 15) // 16) * ((scene.w + 15) // 16)
    if hits.sum().item() < max(300, tiles):
        return None
    features = torch.cat((scene.colors, z[:, None]), dim=1)
    args = xy, z, radii, conics, hits, features, scene.opacity, scene.h, scene.w
    old, old_alpha = rasterize_gaussians(*args, background=xy.new_zeros(4), return_alpha=True)
    new, new_alpha = rasterize(*args)
    old = old / old_alpha[..., None].clamp_min(1e-5)
    new = new / new_alpha[..., None].clamp_min(1e-5)
    return new - old, old_alpha, new_alpha


@torch.no_grad()
def compare(run, stride):
    state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
    rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    if not rows or state["timestamp"] != rows[-1]["timestamp"]:
        raise ValueError("The saved map must correspond to the final trajectory entry")
    fields = ("means", "scales", "quats", "features_dc", "features_rest", "opacities")
    model = SimpleNamespace(
        config=OnlineMapper().config.pipeline.model,
        step=state["step"] - 1,
        **{key: state["model"][key].cuda() for key in fields},
    )
    rgb, opacity, depth = Differences(), Differences(), Differences()
    skipped = old_covered = new_covered = 0
    sampled = rows[::stride]
    for row in sampled:
        validate_intrinsics(row["intrinsics"])
        pose = torch.tensor(row["world_from_cv"], device="cuda", dtype=torch.float32)
        if pose.shape != (4, 4) or not torch.isfinite(pose).all():
            raise ValueError(f"Invalid pose at {row['timestamp']}")
        pair = render_pair(FrozenMap(model, pose, row["intrinsics"], HEIGHT, WIDTH))
        if pair is None:
            skipped += 1
            continue
        delta, old_alpha, new_alpha = pair
        old_mask, new_mask = old_alpha >= 0.5, new_alpha >= 0.5
        old_covered += old_mask.sum().item()
        new_covered += new_mask.sum().item()
        rgb.add(delta[..., :3])
        opacity.add(new_alpha - old_alpha)
        depth.add(delta[..., 3][old_mask & new_mask])

    def fraction(count):
        return count / opacity.count if opacity.count else None

    return dict(
        run=run.name,
        frames=len(rows),
        stride=stride,
        compared_views=len(sampled) - skipped,
        skipped_views=skipped,
        depth_coverage=dict(
            min_alpha=0.5,
            gsplat=fraction(old_covered),
            tracking=fraction(new_covered),
            both=fraction(depth.count),
        ),
        rgb=rgb.report(),
        opacity=opacity.report(),
        depth_m=depth.report(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stride", type=int, default=30, help="Sample every Nth saved pose")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    result = compare(args.run, args.stride)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["depth_m"]["samples"]:
        raise SystemExit("No jointly covered depth pixels for comparison")
