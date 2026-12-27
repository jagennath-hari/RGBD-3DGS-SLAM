#!/usr/bin/env python3
"""Prepare ArchVizTinyHouseDay/Data_easy P003 and P006 as RGB-only TUM replays.

Only rgb.txt and rgb/ are runtime inputs. depth/, depth.txt and groundtruth.txt
are offline references. Source data and existing exports are never overwritten.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

TRAJECTORIES = {"P003": 152, "P006": 91}
CROP = (0, 80, 640, 560)
DEPTH_SCALE = 5000
# The native front pinhole has f=320 px and principal point (320, 320).
# Removing 80 rows at each edge only changes cy.
K = np.array([[320.0, 0, 320.0], [0, 320.0, 240.0], [0, 0, 1]])
ENU_FROM_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
BODY_FROM_OPTICAL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def world_from_optical(poses):
    """Convert native forward/right/down poses into optical cameras in ENU."""
    if not np.isfinite(poses).all() or not np.allclose(
        np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5
    ):
        raise ValueError("Expected finite positions and unit xyzw quaternions")
    result = np.tile(np.eye(4), (len(poses), 1, 1))
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    result[:, :3, :3] = ENU_FROM_NED @ rotations @ BODY_FROM_OPTICAL
    result[:, :3, 3] = poses[:, :3] @ ENU_FROM_NED.T
    return result


def encode_depth(rgba):
    # TartanAir packs the four float32 bytes in OpenCV BGRA order.
    bgra = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
    z = bgra.view("<f4")[..., 0].astype(np.float64)
    invalid = ~np.isfinite(z) | (z < 0.5 / DEPTH_SCALE)
    overflow = ~invalid & (z > 65535 / DEPTH_SCALE)
    z[invalid | overflow] = 0
    return np.rint(z * DEPTH_SCALE).astype(np.uint16), int(invalid.sum()), int(overflow.sum())


def reprojection_errors(previous, current, target_from_source):
    """Compare axial depth with the next image on an 8-pixel grid, including occlusions."""
    y, x = np.nonzero(previous[::8, ::8])
    y, x = y * 8, x * 8
    z = previous[y, x] / DEPTH_SCALE
    points = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(K).T * z[:, None]
    points = points @ target_from_source[:3, :3].T + target_from_source[:3, 3]
    points = points[points[:, 2] > 0]
    uv = np.rint((points @ K.T)[:, :2] / points[:, 2:]).astype(int)
    keep = ((uv >= 0) & (uv < (640, 480))).all(axis=1)
    u, v = uv[keep].T
    expected = current[v, u] / DEPTH_SCALE
    valid = expected > 0
    return np.abs(points[keep, 2][valid] - expected[valid])


def prepare(folder, target):
    count = TRAJECTORIES[folder.name]
    times = np.load(folder / "imu/cam_time.npy", allow_pickle=False).astype(np.float64)
    if times.shape != (count,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected one increasing camera timestamp per RGB frame")
    poses = np.loadtxt(folder / "pose_lcam_front.txt", ndmin=2)
    if poses.shape != (count, 7):
        raise ValueError("Unexpected pose count or format")
    transforms = world_from_optical(poses)
    quaternions = Rotation.from_matrix(transforms[:, :3, :3]).as_quat()
    source = {"rgb": "image_lcam_front", "depth": "depth_lcam_front"}
    for kind, directory in source.items():
        suffix = "_depth" if kind == "depth" else ""
        expected = {f"{i:06d}_lcam_front{suffix}.png" for i in range(count)}
        if {p.name for p in (folder / directory).glob("*.png")} != expected:
            raise ValueError(f"Unexpected frame set in {directory}")
        (target / kind).mkdir()
    errors = []
    invalid = overflow = 0
    previous = None
    indexes = {"rgb": [], "depth": [], "groundtruth": []}
    for i, (time, pose, q) in enumerate(zip(times, transforms, quaternions, strict=True)):
        stamp = f"{time:.9f}"
        stem = f"{i:06d}_lcam_front"
        with Image.open(folder / source["rgb"] / f"{stem}.png") as im:
            if im.size != (640, 640) or im.mode != "RGB":
                raise ValueError("Expected native 640x640 RGB frames")
            im.crop(CROP).save(target / f"rgb/{i:06d}.png", compress_level=1)
        with Image.open(folder / source["depth"] / f"{stem}_depth.png") as im:
            if im.size != (640, 640) or im.mode != "RGBA":
                raise ValueError("Expected native packed RGBA depth")
            depth, bad, large = encode_depth(np.asarray(im.crop(CROP)))
        invalid += bad
        overflow += large
        Image.fromarray(depth).save(target / f"depth/{i:06d}.png", compress_level=1)
        for kind in source:
            indexes[kind].append(f"{stamp} {kind}/{i:06d}.png")
        values = " ".join(f"{v:.15g}" for v in [*pose[:3, 3], *q])
        indexes["groundtruth"].append(f"{stamp} {values}")
        if previous is not None:
            errors.append(
                reprojection_errors(previous, depth, np.linalg.inv(pose) @ transforms[i - 1])
            )
        previous = depth
    for name, lines in indexes.items():
        (target / f"{name}.txt").write_text("\n".join(lines) + "\n")
    errors = np.concatenate(errors)
    if not len(errors):
        raise ValueError("No temporal reference depth overlap")
    return dict(
        trajectory=folder.name,
        frames=count,
        pixels=count * 640 * 480,
        invalid=invalid,
        overflow=overflow,
        reprojected=len(errors),
        median_absolute_z_error_m=float(np.median(errors)),
        within_5cm=float(np.mean(errors <= 0.05)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="ArchVizTinyHouseDay/Data_easy directory")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    source, output = args.source.resolve(strict=True), args.output.resolve()
    if output == source or source in output.parents:
        parser.error("Keep outputs outside the source tree")
    output.mkdir(parents=True, exist_ok=True)
    for name in TRAJECTORIES:
        destination = output / f"tartanair_house_{name.lower()}"
        if destination.exists() or destination.is_symlink():
            parser.error(f"Destination already exists: {destination}")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            result = prepare(source / name, Path(tmp))
            Path(tmp).rename(destination)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
