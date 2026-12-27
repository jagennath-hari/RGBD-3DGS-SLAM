"""Run the pinned MonoGS rendering evaluator on the saved pre-refinement map."""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from munch import munchify
from PIL import Image

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.utils.graphics_utils import focal2fov
from utils.camera_utils import Camera
from utils.eval_utils import eval_rendering
from utils.slam_utils import get_median_depth


class RGB:
    def __init__(self, timestamps):
        index = np.loadtxt("/data/rgb.txt", dtype=str)
        if not np.array_equal(index[:, 0].astype(float), timestamps):
            raise ValueError("RGB index differs from the replay")
        self.files = [Path("/data") / name for name in index[:, 1]]

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            rgb = np.array(image.convert("RGB"))
        return torch.from_numpy(rgb).permute(2, 0, 1).cuda().float() / 255, None, None


def visibility(run, frames, model, pipe, background, keyframes):
    """Hold the map, poses and preceding keyframe fixed while varying the overlap test."""

    def overlap(a, b):
        return (a & b).sum() / (a | b).sum().clamp_min(1)

    rows = []
    last_touched = last_centers = previous = None
    for i, cam in enumerate(frames):
        package = render(cam, model, pipe, background)
        touched = package["n_touched"] > 0
        median = get_median_depth(package["depth"], package["opacity"])
        # Mirror SplatSLAM online.observation_masks in OpenCV coordinates.
        depth = torch.from_numpy(np.load(run / f"neural_depth/depth_data_{i}.npy")).cuda()
        h, w = depth.shape
        x, y, z = (model.get_xyz @ cam.R.T + cam.T).unbind(-1)
        u = (cam.fx * x / z + cam.cx).floor().long()
        v = (cam.fy * y / z + cam.cy).floor().long()
        d = depth[v.clamp(0, h - 1), u.clamp(0, w - 1)]
        inside = (z > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        centers = inside & (d > 0) & ((z - d).abs() <= 0.15 * d + 0.05)
        if i:
            distance = (cam.camera_center - previous).norm()
            rows.append(
                torch.stack(
                    [
                        overlap(touched, last_touched),
                        overlap(centers, last_centers),
                        distance / median,
                        distance / depth[depth > 0].median(),
                    ]
                )
            )
        if i in keyframes:
            last_touched, last_centers, previous = touched, centers, cam.camera_center
    np.savetxt(
        "/scores/visibility.csv",
        torch.stack(rows).cpu().numpy(),
        delimiter=",",
        header="touch_iou,center_iou,translation_per_rendered_depth,translation_per_predicted_depth",
    )


@torch.no_grad()
def main():
    run = Path("/run_data")
    data = json.loads((run / "estimates.json").read_text())
    dataset = RGB(json.loads((run / "timestamps.json").read_text()))
    config = yaml.safe_load((run / "config.yml").read_text())
    model = GaussianModel(0, config=config)
    model.load_ply(str(run / "point_cloud/final/point_cloud.ply"))
    k = np.asarray(data["intrinsics"])
    fx, fy, cx, cy = k[[0, 1, 0, 1], [0, 1, 2, 2]]
    _, h, w = dataset[0][0].shape
    frames = [None] * data["frames"]
    pipe = munchify(config["pipeline_params"])
    background = torch.zeros(3, device="cuda")
    for i in range(len(frames)):
        cam = Camera.init_from_gui(
            i, torch.eye(4), focal2fov(fx, w), focal2fov(fy, h), fx, fy, cx, cy, h, w
        )
        w2c = torch.tensor(np.linalg.inv(data["final"][i]), dtype=torch.float32)
        cam.update_RT(w2c[:3, :3], w2c[:3, 3])
        frames[i] = cam
    evaluated = len(set(range(0, len(frames) - 1, 5)) - set(data["keyframes"]))
    with tempfile.TemporaryDirectory() as tmp:
        result = eval_rendering(
            frames,
            model,
            dataset,
            tmp,
            pipe,
            background,
            data["keyframes"],
            iteration="before_opt",
        )
    Path("/scores/native-images.json").write_text(
        json.dumps(dict(evaluated=evaluated, **result), indent=2, allow_nan=False) + "\n"
    )
    visibility(run, frames, model, pipe, background, set(data["keyframes"]))


if __name__ == "__main__":
    main()
