"""Transport Gaussian geometry and Adam statistics with keyframe corrections."""

import numpy as np
import torch
from gsplat._torch_impl import quat_to_rotmat
from scipy.spatial.transform import Rotation

from places import move_map


def _moments(optimizer, param, basis):
    """Transport the gradient and the diagonal approximation of its covariance."""
    state = optimizer.state.get(param)
    if state:
        for name, transform in (("exp_avg", basis), ("exp_avg_sq", basis.square())):
            moment = state[name]
            moment.copy_(torch.einsum("nij,nj->ni", transform, moment))


def _left(q):
    """Quaternion product with the world correction on the left (wxyz)."""
    w, x, y, z = q.unbind(1)
    return torch.stack((w, -x, -y, -z, x, w, -z, y, y, z, w, -x, z, -y, x, w), dim=1).view(-1, 4, 4)


def _secondary(places, mapper, cameras, samples, loops):
    """Find the best visible neighbour among adjacent cameras and revisits."""
    points, owner = mapper.model.means, mapper.owner
    count = len(cameras)
    k = points.new_tensor([f["intrinsics"] for f in places.features])
    # Keep a compact depth grid per view. Historical depth remains on the CPU.
    stride = 8
    grids = []
    for view in places.views:
        sample = samples.get(id(view))
        grid = None if sample is None else sample["depth_image"][::stride, ::stride, 0]
        grids.append(grid)
    first = next((g for g in grids if g is not None), None)
    if first is None:
        return owner, points.new_zeros((len(owner), 1))
    # Batch historical transfers to avoid one device synchronization per camera.
    depth = points.new_zeros((count, *first.shape))
    for on_cpu in (True, False):
        ids = [i for i, g in enumerate(grids) if g is not None and g.is_cpu == on_cpu]
        if ids:
            depth[ids] = torch.stack([grids[i] for i in ids]).to(points)
    h, w = depth.shape[1:]
    neighbours = [owner - 1, owner + 1]
    if loops:
        link = np.full(count, -1)
        for i, j, *_ in loops:
            link[i], link[j] = j, i
        neighbours.append(owner.new_tensor(link)[owner])

    best, best_weight = owner, points.new_zeros(len(owner))
    for candidate in neighbours:
        valid = (candidate >= 0) & (candidate < count)
        index = candidate.clamp(0, count - 1)
        view = cameras[index]
        xyz = torch.einsum("ni,nij->nj", points - view[:, :, 3], view[:, :, :3])
        z = xyz[:, 2]
        pixel = xyz[:, :2] * k[index, :2] / z.clamp_min(1e-5)[:, None] + k[index, 2:]
        x, y = (pixel / stride).round().long().unbind(1)
        valid &= (z > places.near_plane) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        seen = depth[index, y.clamp(0, h - 1), x.clamp(0, w - 1)]
        # Reject depth discontinuities and views facing the opposite direction.
        gap = (seen - z).abs() / (0.03 + 0.04 * z.clamp_min(0))
        cosine = (cameras[owner, :, 2] * view[:, :, 2]).sum(1).clamp(0, 1)
        weight = 0.35 * cosine * (1 - gap)
        use = valid & torch.isfinite(weight) & (weight > best_weight)
        best, best_weight = torch.where(use, index, best), torch.where(use, weight, best_weight)
    return best, best_weight[:, None]


def _scale_change(places, n):
    """Convert absolute graph depth estimates into incremental camera-relative changes."""
    values = getattr(places.graph, "scales", None)
    if values is None or len(values) == 0:
        return np.ones(n)
    scales = np.asarray(values, dtype=float)
    if scales.shape != (n,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Expected a positive depth multiplier per keyframe")
    old = getattr(places, "applied_scales", [])
    previous = np.ones(n)
    previous[: len(old)] = old
    places.applied_scales = scales.copy()
    return scales / previous


def warp(places, mapper, deltas, loops):
    """Apply each world correction about the original optical centre."""
    model, owner = mapper.model, mapper.owner
    scales = _scale_change(places, len(deltas))
    scaled = bool(np.any(scales != 1))
    blend = "multiview-warp" in places.experiments
    basis = model.means.new_tensor(deltas[:, :3, :3])
    turns = Rotation.from_matrix(deltas[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    q = model.means.new_tensor(turns)
    if not blend and not scaled:
        move_map(model, owner, deltas)
        _moments(mapper.optimizer, model.means, basis[owner])
        _moments(mapper.optimizer, model.quats, _left(q)[owner])
        return {}, False

    samples = {id(v): s for group in (mapper.window, mapper.history) for v, s in group}
    cameras = torch.stack([v.camera_to_worlds[0] for v in places.views])
    cameras = cameras * cameras.new_tensor([1, -1, -1, 1])
    factors = model.means.new_tensor(scales)[:, None]
    translation = model.means.new_tensor(deltas[:, :3, 3])

    def transform(ids):
        center = cameras[ids, :, 3]
        xyz = center + factors[ids] * (model.means - center)
        return torch.einsum("nij,nj->ni", basis[ids], xyz) + translation[ids]

    xyz, rotation, log_scale = transform(owner), q[owner], factors[owner].log()
    stats = {}
    if blend:
        secondary, w = _secondary(places, mapper, cameras, samples, loops)
        xyz = torch.lerp(xyz, transform(secondary), w)
        log_scale = torch.lerp(log_scale, factors[secondary].log(), w)
        # Antipodal quaternions represent the same rotation. Align signs before
        # interpolation to stay on the short arc, including around 180 degrees.
        other = q[secondary]
        other = torch.where((rotation * other).sum(1, keepdim=True) < 0, -other, other)
        rotation = torch.nn.functional.normalize(torch.lerp(rotation, other, w), dim=1)
        stats["graph_warp_blended"] = int((w > 0).sum())
    left = _left(rotation)
    model.means.copy_(xyz)
    model.quats.copy_(torch.einsum("nij,nj->ni", left, model.quats))
    if scaled:
        model.scales.add_(log_scale)
        for view, scale in zip(places.views, scales):
            sample = samples.get(id(view))
            if sample is not None and scale != 1:
                sample["depth_image"] = sample["depth_image"] * float(scale)
                sample.pop("observed", None)
    # Gradients transform by the inverse transpose of the local similarity.
    _moments(mapper.optimizer, model.means, quat_to_rotmat(rotation) / log_scale.exp()[:, :, None])
    _moments(mapper.optimizer, model.quats, left)
    return stats, scaled
