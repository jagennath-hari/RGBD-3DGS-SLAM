"""Build a small posed Nerfstudio scene from FR3 RGB and ground-truth poses."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Freiburg 3 RGB is already undistorted. Keep OpenCV pixel coordinates for SIFT.
K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])
CV_TO_GL = np.diag([1, -1, -1, 1])


def triangulate(left, right):
    """Keep training-view matches in front of both cameras with small reprojection error."""
    p1, xy1, desc1, image = left
    p2, xy2, desc2, _ = right
    matches = cv2.BFMatcher().knnMatch(desc1, desc2, k=2)
    pairs = [(a.queryIdx, a.trainIdx) for a, b in matches if a.distance < 0.75 * b.distance]
    if not pairs:
        return np.empty((0, 6))
    i, j = np.array(pairs).T
    x, y = xy1[i], xy2[j]
    homogeneous = cv2.triangulatePoints(p1, p2, x.T, y.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        points = homogeneous / homogeneous[3]
        keep = np.isfinite(points).all(axis=0)
        for projection, pixels in ((p1, x), (p2, y)):
            uvz = projection @ points
            error = np.linalg.norm(uvz[:2] / uvz[2] - pixels.T, axis=0)
            keep &= (uvz[2] > 0.3) & (uvz[2] < 8) & (error < 2)
    u, v = x[keep].astype(int).T
    return np.column_stack((points[:3, keep].T, image[v, u, ::-1]))


def associate_depth(rgb, depth):
    """Keep the original RGB split and require distinct registered sensor frames."""
    stamps = depth[:, 0].astype(float)
    matches = []
    used = set()
    for stamp in rgb[:, 0].astype(float):
        offsets = abs(stamps - stamp)
        idx = offsets.argmin()
        if offsets[idx] > 0.020 or not np.isfinite(offsets[idx]):
            raise ValueError(f"No depth within 20 ms of {stamp}")
        if depth[idx, 1] in used:
            raise ValueError(f"Repeated depth file for RGB frame {stamp}")
        used.add(depth[idx, 1])
        matches.append(depth[idx])
    return matches


def sensor_depth(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (480, 640) or raw.dtype != np.uint16:
        raise ValueError(f"Expected registered 640x480 uint16 TUM depth at {path}")
    return raw.astype(np.float32) / 5000.0


def backproject(depth, image, world_from_cv, stride=8):
    """Use pixel indices with OpenCV K and axial z in metres."""
    v, u = np.mgrid[stride // 2 : depth.shape[0] : stride, stride // 2 : depth.shape[1] : stride]
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    u, v, z = u[valid], v[valid], z[valid]
    rays = np.linalg.solve(K, np.vstack((u, v, np.ones_like(u))))
    points = world_from_cv[:3, :3] @ (rays * z) + world_from_cv[:3, 3:4]
    return np.column_stack((points.T, image[v, u, ::-1]))


def prepare(dataset: Path, scene: Path, mode="baseline"):
    """Reserve the middle frame for evaluation before extracting any features."""
    rgb = np.loadtxt(dataset / "rgb.txt", dtype=str)
    truth = np.loadtxt(dataset / "groundtruth.txt")
    selected = rgb[60:160:6]
    if len(selected) != 17:
        raise ValueError("Expected the Freiburg 3 long office sequence")
    scene.mkdir()
    (scene / "images").mkdir()
    depth_init = mode in ("depth-init", "rgbd")
    if mode != "baseline":
        matches = associate_depth(selected, np.loadtxt(dataset / "depth.txt", dtype=str, ndmin=2))
        (scene / "depth").mkdir()
    clouds = []
    frames, train, features = [], [], []
    sift = cv2.SIFT_create(nfeatures=2000)
    for index, (stamp, path) in enumerate(selected):
        dt = abs(truth[:, 0] - float(stamp))
        if dt.min() > 0.02:
            raise ValueError(f"No pose within 20 ms for {stamp}")
        pose = truth[dt.argmin()]
        world_from_cv = np.eye(4)
        world_from_cv[:3, :3] = Rotation.from_quat(pose[4:]).as_matrix()
        world_from_cv[:3, 3] = pose[1:4]
        name = f"images/{stamp}.png"
        image = cv2.imread(str(dataset / path))
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f"Missing or invalid FR3 image: {path}")
        if not cv2.imwrite(str(scene / name), image):
            raise OSError(f"Could not write {name}")
        frames.append({"file_path": name, "transform_matrix": (world_from_cv @ CV_TO_GL).tolist()})
        if mode != "baseline":
            depth_stamp, depth_path = matches[index]
            depth = sensor_depth(dataset / depth_path)
            depth_name = f"depth/{stamp}.npy"
            np.save(scene / depth_name, depth, allow_pickle=False)
            frames[-1].update(depth_file_path=depth_name, sensor_timestamp=depth_stamp)
        if index == len(selected) // 2:
            held_out = [name]
            continue
        train.append(name)
        if depth_init:
            clouds.append(backproject(depth, image, world_from_cv))
            continue
        keypoints, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if len(keypoints) < 2:
            raise ValueError(f"Insufficient features in {name}")
        xy = np.array([key.pt for key in keypoints])
        features.append((K @ np.linalg.inv(world_from_cv)[:3], xy, desc, image))

    if depth_init:
        # One observation per 3 cm voxel keeps repeated surfaces from dominating initialization.
        points = np.concatenate(clouds)
        _, first = np.unique(np.floor(points[:, :3] / 0.03), axis=0, return_index=True)
        seeds = points[first]
    else:
        seeds = np.concatenate([triangulate(a, b) for a, b in zip(features, features[3:])])
        seeds = np.unique(seeds, axis=0)
    if len(seeds) < 100:
        raise ValueError(f"Insufficient seed points ({len(seeds)})")
    header = f"""ply
format ascii 1.0
element vertex {len(seeds)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header"""
    np.savetxt(
        scene / "sparse.ply", seeds, fmt="%.9g %.9g %.9g %d %d %d", header=header, comments=""
    )
    metadata = {
        "camera_model": "OPENCV",
        "w": 640,
        "h": 480,
        "fl_x": K[0, 0],
        "fl_y": K[1, 1],
        "cx": K[0, 2] + 0.5,
        "cy": K[1, 2] + 0.5,
        "ply_file_path": "sparse.ply",
        "frames": frames,
        "train_filenames": train,
        "val_filenames": held_out,
        "test_filenames": held_out,
    }
    (scene / "transforms.json").write_text(json.dumps(metadata, indent=2))
    return len(seeds)
