"""Compare two installed CUDA trackers using the same frozen MonoGS map and poses.

Run first in the MonoGS image, then the SplatSLAM image. Only arrays cross
the boundary. Neither tracker imports the other implementation.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

native = sys.argv[1] == "monogs"
run, work = Path("/run_data"), Path("/work")
if native:
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene.gaussian_model import GaussianModel
    from gaussian_splatting.utils.graphics_utils import focal2fov
    from utils.camera_utils import Camera
else:
    from gaussian_splatting_slam.raster_tracking import FrozenMap


def draw(params, pose, k):
    """Return RGB, raw axial depth, opacity, and a camera-frame twist gradient."""
    if native:
        model = GaussianModel(0)
        for name, value in params.items():
            setattr(model, name, value)
        fx, fy, cx, cy = k
        cam = Camera.init_from_gui(
            0, torch.eye(4), focal2fov(fx, 640), focal2fov(fy, 480), fx, fy, cx, cy, 480, 640
        )
        w2c = torch.linalg.inv(pose)
        cam.update_RT(w2c[:3, :3], w2c[:3, 3])
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False)
        out = render(cam, model, pipe, torch.zeros(3, device="cuda"))
        image = torch.cat([out["render"], out["depth"], out["opacity"]]).permute(1, 2, 0)

        def gradient(loss):
            return torch.cat(torch.autograd.grad(loss, (cam.cam_rot_delta, cam.cam_trans_delta)))
    else:
        model = SimpleNamespace(
            means=params["_xyz"],
            quats=params["_rotation"],
            scales=params["_scaling"],
            opacities=params["_opacity"],
            features_dc=params["_features_dc"][:, 0],
            features_rest=params["_features_rest"],
            step=0,
            config=SimpleNamespace(sh_degree_interval=1, sh_degree=0),
        )
        scene = FrozenMap(model, pose, k, 480, 640, downsample=1)
        local = torch.zeros(6, device="cuda", requires_grad=True)
        rgb, z, alpha = scene.render(local, normalize=False)
        image = torch.cat([rgb, z[..., None], alpha[..., None]], dim=-1)

        def gradient(loss):
            grad = torch.autograd.grad(loss, local)[0].view(2, 3)
            return (grad @ pose[:3, :3]).flatten()

    return image, gradient


def check_axial_derivative():
    # At the optical axis the screen center should be invariant to axial motion.
    # Compare red at an off-axis pixel, which also depends on the footprint size.
    params = dict(
        _xyz=[[0.0, 0.0, 2.0]],
        _rotation=[[1.0, 0.0, 0.0, 0.0]],
        _scaling=[[np.log(0.02)] * 3],
        _opacity=[[0.0]],
        _features_dc=[[[0.0, 0.0, 0.0]]],
        _features_rest=np.empty((1, 0, 3)),
    )
    params = {k: torch.tensor(v, device="cuda", dtype=torch.float32) for k, v in params.items()}
    results = []
    for cx, cy in [(320.0, 240.0), (324.0, 252.0)]:

        def sample(t):
            pose = torch.eye(4, device="cuda")
            pose[2, 3] = -t
            image, grad = draw(params, pose, [512.0, 516.0, cx, cy])
            return image[int(cy) + 3, int(cx), 0], grad

        val, grad = sample(0)
        eps = 0.002
        numeric = (sample(eps)[0].item() - sample(-eps)[0].item()) / (2 * eps)
        results.append(dict(cx=cx, cy=cy, numeric=numeric, analytic=grad(val)[5].item()))
    return results


def check_scales(k):
    """Apply each scale formula to the exact same first-frame 8-pixel grid."""
    from scipy.spatial import cKDTree
    from simple_knn._C import distCUDA2

    fx, fy, cx, cy = k
    depth = np.load(run / "neural_depth/depth_data_0.npy")
    v, u = np.mgrid[4:480:8, 4:640:8]
    z = depth[v, u]
    points = (
        np.stack([(u + 0.5 - cx) * z / fx, (v + 0.5 - cy) * z / fy, z], -1)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    points = points[points[:, 2] > 0]
    distances = cKDTree(points).query(points, 4)[0][:, 1:]
    gpu = distCUDA2(torch.from_numpy(points).cuda()).cpu().numpy()
    reference = np.mean(distances**2, axis=1)
    np.testing.assert_allclose(gpu, reference, rtol=1e-5, atol=1e-9)
    point_size = min(0.05, 0.01 * np.median(depth))
    mono = np.sqrt(np.maximum(1e-7, gpu) * point_size)
    splat = distances.mean(axis=1)
    return dict(
        points=len(points),
        knn_max_error_m2=float(np.max(np.abs(gpu - reference))),
        mono_median_m=float(np.median(mono)),
        splat_median_m=float(np.median(splat)),
        mono_median_px=float(np.median(mono * fx / points[:, 2])),
        splat_median_px=float(np.median(splat * fx / points[:, 2])),
    )


def probe_splatslam(files, timestamps):
    """Replay the objective on a frozen SplatSLAM map with two near planes."""
    from functools import partial
    from unittest.mock import patch

    import gaussian_splatting_slam.raster_tracking as tracking
    from gaussian_splatting_slam.tracking_loss import TrackingLoss
    from PIL import Image

    state = torch.load("/source/map.pt", weights_only=True, map_location="cuda")
    model = SimpleNamespace(
        **state["model"], step=0, config=SimpleNamespace(sh_degree_interval=1, sh_degree=0)
    )
    rows = list(map(json.loads, Path("/source/trajectory.jsonl").read_text().splitlines()))
    if [r["timestamp"] for r in rows] != timestamps or state["timestamp"] != timestamps[-1]:
        raise ValueError("expected the same RGB timestamps and a complete map")
    projection = tracking.project_gaussians
    pairs = []
    for i, row in enumerate(rows):
        pose = torch.tensor(row["world_from_cv"], device="cuda")
        with Image.open(Path("/data") / files[i]) as image:
            rgb = torch.tensor(np.array(image.convert("RGB")), device="cuda")
        depth = torch.from_numpy(np.load(run / f"neural_depth/depth_data_{i}.npy")).cuda()
        objective = TrackingLoss({"depth_image": depth[..., None], "image": rgb})
        scene = FrozenMap(model, pose, row["intrinsics"], 480, 640, downsample=1)
        gradients = []
        for threshold in (0.01, 0.2):
            delta = torch.zeros(6, device="cuda", requires_grad=True)
            with patch.object(
                tracking, "project_gaussians", partial(projection, clip_thresh=threshold)
            ):
                loss, _ = objective(*scene.render(delta, normalize=False))
            gradients.append(torch.autograd.grad(loss, delta)[0])
        pairs.append(torch.stack(gradients))
    a, b = torch.stack(pairs).double().unbind(1)
    relative = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-8)
    if not torch.isfinite(relative).all():
        raise ValueError("invalid gradient comparison")
    return dict(
        frames=len(rows),
        changed_over_20_percent=int((relative > 0.2).sum()),
        norm_over_twice=int((a.norm(dim=-1) > 2 * b.norm(dim=-1)).sum()),
    )


def main():
    result = dict(axial=check_axial_derivative())
    info = json.loads((run / "estimates.json").read_text())
    if native:
        model = GaussianModel(0)
        model.load_ply(str(run / "point_cloud/final/point_cloud.ply"))
        params = {
            k: getattr(model, k).detach()
            for k in ("_xyz", "_rotation", "_scaling", "_opacity", "_features_dc", "_features_rest")
        }
        np.savez(work / "inputs.npz", **{k: v.cpu().numpy() for k, v in params.items()})
    else:
        with np.load(work / "inputs.npz") as f:
            params = {k: torch.from_numpy(v).cuda() for k, v in f.items()}
    k = np.asarray(info["intrinsics"])[[0, 1, 0, 1], [0, 1, 2, 2]].tolist()
    if native:
        result["scales"] = check_scales(k)
    ids = sorted(set(range(0, info["frames"], 128)) | {921, 1000, 1016, 1031, 1036, 2060})
    errors = []
    gradients = []
    files = np.loadtxt("/data/rgb.txt", dtype=str, usecols=1)
    for i in ids:
        # Use one proper rotation for both implementations so inverse and
        # transpose agree despite accumulated float32 tracking roundoff.
        matrix = np.asarray(info["final"][i])
        u, _, vt = np.linalg.svd(matrix[:3, :3])
        matrix[:3, :3] = u @ vt
        pose = torch.tensor(matrix, device="cuda", dtype=torch.float32)
        selected = params
        if sys.argv[1] == "clip":
            # Match MonoGS's near plane for this frozen-camera probe only.
            keep = (params["_xyz"] - pose[:3, 3]) @ pose[:3, 2] > 0.2
            selected = {key: value[keep] for key, value in params.items()}
        image, grad = draw(selected, pose, k)
        path = work / f"frame-{i}.npy"
        if native:
            np.save(path, image.detach().cpu().numpy())
            # Apply the same upstream RGB and depth derivatives in both engines.
            from PIL import Image

            with Image.open(Path("/data") / files[i]) as rgb:
                target = torch.tensor(np.array(rgb.convert("RGB")), device="cuda") / 255
            target_z = torch.from_numpy(np.load(run / f"neural_depth/depth_data_{i}.npy")).cuda()
            upstream = torch.empty_like(image[:, :, :4])
            upstream[:, :, :3] = (
                0.3 * (image[:, :, :3].detach() - target).sign() * image[:, :, 4:5].detach()
            )
            upstream[:, :, 3] = (
                0.1 * (image[:, :, 3].detach() - target_z).sign() * (image[:, :, 4].detach() > 0.95)
            )
            np.save(work / f"grad-{i}.npy", upstream.cpu().numpy())
        else:
            upstream = torch.from_numpy(np.load(work / f"grad-{i}.npy")).cuda()
            diff = image.detach() - torch.from_numpy(np.load(path)).cuda()
            errors.append(diff.square().mean((0, 1)).cpu().numpy())
        gradients.append(grad((image[:, :, :4] * upstream).sum() / (480 * 640)).cpu().numpy())
    g = np.stack(gradients)
    result.update(indices=ids, gradients=g.tolist())
    if not native:
        ms = np.mean(errors, axis=0)
        result.update(
            rgb_rmse=float(np.sqrt(ms[:3].mean())),
            z_rmse=float(np.sqrt(ms[3])),
            alpha_rmse=float(np.sqrt(ms[4])),
        )
        ref = np.asarray(json.loads((work / "monogs.json").read_text())["gradients"])
        for label, s in [("rotation", slice(0, 3)), ("translation", slice(3, 6))]:
            a, b = g[:, s], ref[:, s]
            cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            result[label] = dict(
                median_cosine=float(np.median(cosine)),
                min_cosine=float(cosine.min()),
                relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            )
    if sys.argv[1] == "clip" and Path("/source/map.pt").exists():
        result["frozen_splatslam"] = probe_splatslam(
            files, json.loads((run / "timestamps.json").read_text())
        )
    (work / f"{sys.argv[1]}.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
