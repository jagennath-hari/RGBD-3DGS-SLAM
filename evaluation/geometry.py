"""Offline depth and surface scores for completed RGB-D maps."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import audit, images, trajectory

InsufficientSupport = trajectory.InsufficientSupport
# Offline RGB-D reference cameras. Depth images are registered to the RGB sensor.
# Sequences from the same Freiburg camera share its RGB calibration.
CAMERAS = {
    "fr1-desk": (
        (517.306408, 516.469215, 318.643040, 255.313989),
        (0.262383, -0.953104, -0.005358, 0.002628, 1.163314),
    ),
    "fr2-xyz": (
        (520.90862, 521.007327, 325.141442, 249.701764),
        (0.2312, -0.7849, -0.0033, -0.0001, 0.9172),
    ),
    "fr3-office": ((535.4, 539.2, 320.1, 247.6), None),
}
for family, sequences in (
    ("fr1-desk", ("fr1-desk2", "fr1-room", "fr1-plant", "fr1-360", "fr1-teddy")),
    (
        "fr2-xyz",
        (
            "fr2-desk",
            "fr2-coke",
            "fr2-flowerbouquet",
            "fr2-pioneer-360",
            "fr2-pioneer-slam",
            "fr2-pioneer-slam2",
            "fr2-pioneer-slam3",
        ),
    ),
    ("fr3-office", ("fr3-teddy", "fr3-walking-xyz", "fr3-large-cabinet")),
):
    CAMERAS.update(dict.fromkeys(sequences, CAMERAS[family]))
DEPTH_SCALE = 5000.0
TIME_LIMIT = 0.010
GRID = 4
VOXEL = 0.02
MIN_VIEWS = 3


def reference_camera(sequence):
    """Map raw pixels to their corresponding undistorted pinhole coordinates."""
    if sequence not in CAMERAS:
        raise ValueError("No registered reference camera for this sequence")
    intrinsics, distortion = CAMERAS[sequence]
    if distortion is None:
        return intrinsics, None

    import cv2

    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    pixels = np.dstack(np.meshgrid(np.arange(640), np.arange(480))).astype(np.float32)
    pinhole = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, np.array(distortion), P=k)
    return intrinsics, pinhole.reshape(pixels.shape)


def match_depth(rgb, depth, *, interrupted=False):
    """Mutual nearest timestamps within 10 ms. Do not reuse a sensor image."""
    for times in (rgb, depth):
        if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError("Expected increasing finite timestamps")

    def nearest(source, query):
        upper = np.searchsorted(source, query).clip(0, len(source) - 1)
        lower = (upper - 1).clip(0)
        return np.where(abs(source[lower] - query) <= abs(source[upper] - query), lower, upper)

    d = nearest(depth, rgb)
    keep = (nearest(rgb, depth)[d] == np.arange(len(rgb))) & (abs(rgb - depth[d]) <= TIME_LIMIT)
    if interrupted:
        keep &= (depth[d] >= rgb[0]) & (depth[d] <= rgb[-1])
    return np.flatnonzero(keep), d[keep]


class DepthErrors:
    def __init__(self):
        self.observed = self.covered = self.absolute = self.squared = self.signed = 0
        self.within = 0

    def add(self, target, prediction):
        observed = target > 0
        self.observed += int(observed.sum())
        mask = observed & (prediction > 0) & np.isfinite(prediction)
        residual = prediction[mask] - target[mask]
        self.signed += float(residual.sum(dtype=np.float64))
        errors = np.abs(residual)
        self.covered += errors.size
        self.absolute += float(errors.sum(dtype=np.float64))
        self.squared += float(np.square(errors).sum(dtype=np.float64))
        self.within += int((errors <= 0.1).sum())

    def result(self):
        if not self.covered:
            raise InsufficientSupport("No covered sensor pixels")
        return dict(
            valid_sensor_pixels=self.observed,
            covered_pixels=self.covered,
            coverage=self.covered / self.observed,
            rmse_m=(self.squared / self.covered) ** 0.5,
            mae_m=self.absolute / self.covered,
            bias_m=self.signed / self.covered,
            within_10cm_of_all_valid=self.within / self.observed,
        )


def backproject(z, intrinsics, pose, pinhole=None):
    fx, fy, cx, cy = intrinsics
    v, u = np.nonzero((z > 0) & np.isfinite(z))
    depth = z[v, u]
    u, v = u * GRID, v * GRID
    if pinhole is not None:
        u, v = pinhole[v, u].T
    xyz = np.column_stack(((u - cx) * depth / fx, (v - cy) * depth / fy, depth))
    return xyz @ pose[:3, :3].T + pose[:3, 3]


class Surface:
    """Count unique contributing views per voxel using packed signed coordinates."""

    def __init__(self):
        self.views = []

    def add(self, points):
        cells = np.floor(points / VOXEL).astype(np.int64) + (1 << 20)
        if (cells < 0).any() or (cells >= 1 << 21).any():
            raise ValueError("Point outside voxel grid")
        x, y, z = cells.T
        self.views.append(np.unique((x << 42) | (y << 21) | z))

    def points(self):
        keys, n = np.unique(np.concatenate(self.views), return_counts=True)
        self.views.clear()
        keys = keys[n >= MIN_VIEWS]
        if not len(keys):
            raise InsufficientSupport("No multi-view surface support")
        mask = (1 << 21) - 1
        cells = np.column_stack((keys >> 42, (keys >> 21) & mask, keys & mask))
        return (cells - (1 << 20) + 0.5) * VOXEL


def surface_scores(predicted, reference):
    accuracy = cKDTree(reference).query(predicted, workers=4)[0]
    completeness = cKDTree(predicted).query(reference, workers=4)[0]
    result = dict(
        predicted_voxels=len(predicted),
        reference_voxels=len(reference),
        accuracy_m=float(accuracy.mean()),
        completeness_m=float(completeness.mean()),
        chamfer_l1_m=float((accuracy.mean() + completeness.mean()) / 2),
    )
    for cm in (5, 10, 20):
        p = float((accuracy <= cm / 100 + 1e-12).mean())
        r = float((completeness <= cm / 100 + 1e-12).mean())
        result[f"at_{cm}cm"] = dict(
            precision=p, completeness=r, f_score=2 * p * r / (p + r) if p + r else 0
        )
    return result


def evaluate(run, dataset, stride, *, stop=lambda: False):
    model, rows, index, report = images.load_map(run, dataset)
    sequence = report.get("sequence", "fr3-office")
    if not report.get("interrupted"):
        return score_geometry(run, dataset, stride, model, rows, sequence, stop=stop)
    status = audit.coverage_status(len(rows), len(index), True)
    try:
        result = score_geometry(
            run, dataset, stride, model, rows, sequence, interrupted=True, stop=stop
        )
    except InsufficientSupport as error:
        result = dict(
            run=run.name, sequence=sequence, rgb_frames=len(rows), skipped={"geometry": str(error)}
        )
    return {**status, **result}


def score_geometry(
    run, dataset, stride, model, rows, sequence, *, interrupted=False, stop=lambda: False
):
    import torch
    from gaussian_splatting_slam.metric import render_depth
    from scene import make_view

    reference_k, pinhole = reference_camera(sequence)
    times = np.array([r["timestamp"] for r in rows])
    poses = np.array([r["world_from_cv"] for r in rows])
    depth_rows = np.loadtxt(dataset / "depth.txt", dtype=str, ndmin=2)
    if not depth_rows.size:
        raise InsufficientSupport("No sensor depth timestamps")
    stamps, files = depth_rows.T
    stamps = stamps.astype(float)
    rgb, dep = match_depth(times, stamps, interrupted=interrupted)
    if len(dep) < MIN_VIEWS:
        raise InsufficientSupport(f"Need at least {MIN_VIEWS} matching depth views")
    gt = dataset / "groundtruth.txt"
    metadata = {}
    keep, reference, *_ = trajectory.match_reference(gt, times, 0.1, metadata=metadata)
    transform = trajectory.rigid_transform(poses[keep], reference)
    valid, cameras, *_ = trajectory.match_reference(gt, stamps[dep], 0.1)
    matched = int(valid.sum())
    rgb, dep, cameras = rgb[valid][::stride], dep[valid][::stride], cameras[::stride]
    if len(dep) < MIN_VIEWS:
        raise InsufficientSupport("Too few matched depth views after reference matching and stride")
    inverse = np.linalg.inv(transform)
    batch = {"image": np.empty((480, 640, 3), dtype=np.uint8)}
    params = (
        model.means,
        model.scales.exp(),
        torch.nn.functional.normalize(model.quats),
        getattr(model, "geometry_logits", model.opacities).sigmoid(),
    )

    def render(pose, camera):
        view = make_view(torch.as_tensor(pose, dtype=torch.float32, device="cuda"), camera, batch)
        z, alpha = render_depth(view, *params)
        return torch.where(alpha >= 0.5, z, 0)[..., 0].cpu().numpy()

    local, aligned = DepthErrors(), DepthErrors()
    by_range = {name: DepthErrors() for name in ("through_2m", "2_to_4m", "beyond_4m")}
    reconstructed, measured = Surface(), Surface()
    evaluated = 0
    for r, d, pose in zip(rgb, dep, cameras, strict=True):
        if stop():
            break
        path = Path(files[d])
        if path.parent != Path("depth") or path.suffix != ".png":
            raise ValueError("Expected a depth PNG")
        with Image.open(dataset / path) as image:
            raw = np.asarray(image)
        if raw.shape != (480, 640) or raw.dtype.kind not in "iu" or raw.itemsize < 2:
            raise ValueError("Expected 16-bit 640 x 480 TUM depth")
        target = raw.astype(np.float32) / DEPTH_SCALE
        camera = rows[r]["intrinsics"]
        predicted = render(poses[r], camera)
        local.add(target, predicted)
        global_depth = render(inverse @ pose, reference_k)
        if pinhole is not None:
            import cv2

            global_depth = cv2.remap(global_depth, pinhole, None, cv2.INTER_NEAREST)
        aligned.add(target, global_depth)
        # Bin by sensor depth so each run has the same denominator in every band.
        for errors, mask in zip(
            by_range.values(), (target <= 2, (target > 2) & (target <= 4), target > 4), strict=True
        ):
            errors.add(target[mask], global_depth[mask])
        sensor = target[::GRID, ::GRID]
        visible = np.where(sensor > 0, predicted[::GRID, ::GRID], 0)
        measured.add(backproject(sensor, reference_k, pose, pinhole))
        reconstructed.add(backproject(visible, camera, transform @ poses[r]))
        evaluated += 1
        if evaluated % 50 == 0 and evaluated < len(dep):
            print(f"Depth pairs scored {evaluated}/{len(dep)}", file=sys.stderr, flush=True)
    print(f"Depth pairs scored {evaluated}/{len(dep)}", file=sys.stderr, flush=True)
    stopped = stop()
    delta = abs(times[rgb[:evaluated]] - stamps[dep[:evaluated]])
    result = dict(
        **metadata,
        run=run.name,
        sequence=sequence,
        rgb_frames=len(times),
        depth_frames=len(stamps),
        matched=matched,
        evaluated=evaluated,
        stride=stride,
        max_time_delta_ms=float(delta.max() * 1000) if evaluated else None,
        alignment="SE(3)",
        alignment_frames=int(keep.sum()),
        voxel_m=VOXEL,
        grid_pixels=GRID,
        min_views=MIN_VIEWS,
        estimated_camera=local.result() if local.covered or not stopped else None,
        reference_camera=aligned.result() if aligned.covered or not stopped else None,
        reference_by_range={k: v.result() if v.covered else None for k, v in by_range.items()},
        surface=None,
    )
    if not stopped:
        predicted_points = reconstructed.points()
        if not stop():
            measured_points = measured.points()
            if not stop():
                result["surface"] = surface_scores(predicted_points, measured_points)
    if result["surface"] is None:
        result.update(evaluation_interrupted=True, partial=True, target=len(dep))
    return result


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("/data"))
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    with torch.no_grad():
        print(json.dumps(evaluate(args.run, args.dataset, args.stride), allow_nan=False, indent=2))
