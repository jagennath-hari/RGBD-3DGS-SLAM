"""Optional frame-to-frame initialization in OpenCV camera coordinates."""

import cv2
import numpy as np


MIN_INLIERS = 12
# Below this support OrbXFeat matches the pair again with the network.
WEAK_INLIERS = 100


def solve_motion(
    points, pixels, intrinsics, *, fewest=MIN_INLIERS, ratio=0.25, trials=150, inlier_rows=None
):
    """Estimate previous_from_current from previous 3D points and current pixels."""
    fx, fy, cx, cy = intrinsics
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    try:
        ok, rotation, translation, indices = cv2.solvePnPRansac(
            points,
            pixels,
            camera,
            None,
            iterationsCount=trials,
            reprojectionError=3.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or indices is None:
            return None, 0
        count = len(indices)
        if count < max(fewest, ratio * len(points)):
            return None, count
        keep = indices.ravel()
        rotation, translation = cv2.solvePnPRefineLM(
            points[keep], pixels[keep], camera, None, rotation, translation
        )
        matrix, _ = cv2.Rodrigues(rotation)
    except cv2.error:
        return None, 0

    # PnP maps previous camera points into the current camera. Invert that
    # transform before composing it with the last world_from_cv estimate.
    delta = np.eye(4)
    delta[:3, :3] = matrix.T
    delta[:3, 3] = -matrix.T @ translation.ravel()
    z = points[keep] @ matrix[2] + translation[2, 0]
    if not np.isfinite(delta).all() or np.median(z) <= 0:
        return None, count
    if inlier_rows is not None:
        inlier_rows.extend(keep.tolist())
    return delta, count


class OrbPnP:
    def __init__(self, near_plane, *, retain_matches=False):
        self.near_plane = near_plane
        self.retain_matches = retain_matches
        self.matches = None
        self.detector = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous = None

    def replace_depth(self, depth):
        """Rescale retained rays for the next PnP solve after depth refinement."""
        if self.previous is not None:
            points, _, pixels = self.previous
            x, y = np.rint(pixels).astype(int).T
            points *= (depth[y, x] / points[:, 2])[:, None]

    def update(self, rgb, depth, intrinsics):
        self.matches = None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        features, descriptors = self.detector.detectAndCompute(gray, None)
        previous = self.previous
        self.previous = None
        if descriptors is None or len(features) < MIN_INLIERS:
            return None, 0
        pixels = cv2.KeyPoint_convert(features)
        x, y = np.rint(pixels).astype(int).T
        z = depth[y, x]
        valid = np.isfinite(z) & (z > self.near_plane)
        fx, fy, cx, cy = intrinsics
        rays = (pixels[valid] - [cx, cy]) / [fx, fy]
        points = np.column_stack((rays * z[valid, None], z[valid]))
        # Cache only sparse observations, even if this pair fails to match.
        if len(points) >= MIN_INLIERS:
            self.previous = (
                points,
                descriptors[valid],
                pixels[valid] if self.retain_matches else None,
            )
        if previous is None:
            return None, 0

        points, old_descriptors, old_pixels = previous
        pairs = self.matcher.knnMatch(old_descriptors, descriptors, k=2)
        matches = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        # Each current keypoint can contribute at most one inlier.
        unique = {}
        for match in sorted(matches, key=lambda m: m.distance):
            unique.setdefault(match.trainIdx, match.queryIdx)
        if len(unique) < MIN_INLIERS:
            return None, 0
        ids = list(unique.values())
        targets = pixels[list(unique)]
        keep = [] if self.retain_matches else None
        result = solve_motion(points[ids], targets, intrinsics, inlier_rows=keep)
        if keep:
            rows = np.asarray(ids)[keep]
            self.matches = old_pixels[rows], targets[keep], points[rows]
        return result


class OrbXFeat:
    """Run ORB first and match the pair again with XFeat when few points agree."""

    def __init__(self, near_plane, *, retain_matches=False):
        from xfeat_match import XFeatMatcher

        self.orb = OrbPnP(near_plane, retain_matches=retain_matches)
        self.matches = None
        self.matcher = XFeatMatcher()
        self.previous = None

    def replace_depth(self, depth):
        self.orb.replace_depth(depth)
        rgb, _, intrinsics = self.previous
        self.previous = rgb, depth, intrinsics

    def update(self, rgb, depth, intrinsics):
        delta, count = self.orb.update(rgb, depth, intrinsics)
        self.matches = self.orb.matches
        previous, self.previous = self.previous, (rgb, depth, intrinsics)
        self.used_xfeat = previous is not None and (delta is None or count < WEAK_INLIERS)
        if not self.used_xfeat:
            return delta, count
        old_rgb, old_depth, (fx, fy, cx, cy) = previous
        old, new = self.matcher(old_rgb, rgb)
        x, y = np.rint(old).astype(int).T
        z = old_depth[y, x]
        valid = np.isfinite(z) & (z > self.orb.near_plane)
        rays = (old[valid] - [cx, cy]) / [fx, fy]
        points = np.column_stack((rays * z[valid, None], z[valid]))
        # Blurred frames keep a smaller share of correct matches, so allow a low
        # ratio. Unrelated images can still agree on about 30 points. Require more.
        keep = [] if self.orb.retain_matches else None
        learned, support = solve_motion(
            points,
            new[valid],
            intrinsics,
            fewest=40,
            ratio=0.1,
            trials=300,
            inlier_rows=keep,
        )
        if keep:
            self.matches = old[valid][keep], new[valid][keep], points[keep]
        return (delta, count) if learned is None else (learned, support)
