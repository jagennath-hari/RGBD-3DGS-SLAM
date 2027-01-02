"""Apply keyframe graph corrections to the live RGB-D reconstruction."""

import numpy as np
import torch
from gaussian_splatting_slam.window_adjustment import LocalPose

from map_warp import warp
from pose_graph import inverse


def _pair(places, mapper, loops):
    """Pick the most recent available loop pair, even for a deferred solve."""
    if loops:
        samples = {id(v): s for group in (mapper.history, mapper.window) for v, s in group}
        for i, j, *_ in reversed(loops):
            pair = []
            for index in (j, i):
                view = places.views[index]
                sample = samples.get(id(view))
                if sample is None:
                    break
                device = mapper.model.means.device
                # Keep both sides of the acceptance test on the same objective.
                # Local landmark links and cached observations belong to the live window.
                targets = {
                    key: torch.as_tensor(sample[key], device=device).detach()
                    for key in ("image", "depth_image", "exposure")
                    if sample.get(key) is not None
                }
                pair.append((view, targets))
            if len(pair) == 2:
                return pair, j
    return list(reversed(mapper.window))[:2], None


def _overlap(views, near):
    """Require at least 24 consistent projected surface samples at a loop."""
    (_, source), (_, target) = views
    src, dst = source["depth_image"][..., 0], target["depth_image"][..., 0]
    h, w = dst.shape
    step = 12
    y, x = torch.meshgrid(
        *(torch.arange(0, n, step, device=src.device) for n in src.shape), indexing="ij"
    )
    z = src[y, x]
    source_pose, anchor_pose = (LocalPose(v, s) for v, s in views)
    if source_pose.pose[:3, 2] @ anchor_pose.pose[:3, 2] < 0.5:
        return False
    fx, fy, cx, cy = source_pose.intrinsics
    xyz = torch.stack(((x - cx) * z / fx, (y - cy) * z / fy, z), -1)
    world = xyz @ source_pose.pose[:3, :3].T + source_pose.pose[:3, 3]
    xyz = (world - anchor_pose.pose[:3, 3]) @ anchor_pose.pose[:3, :3]
    fx, fy, cx, cy = anchor_pose.intrinsics
    a, b, c = xyz.unbind(-1)
    u, v = (a * fx / c + cx).round().long(), (b * fy / c + cy).round().long()
    valid = (z > near) & (c > near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    measured = dst[v.clamp(0, h - 1), u.clamp(0, w - 1)]
    return bool((valid & ((measured - c).abs() < 0.04 + 0.05 * c)).sum() >= 24)


def _refine(mapper, views, budget, pose=None):
    """Update Gaussian centres and colors, optionally freeing the loop endpoint.

    The anchor and exposure stay fixed. Local gradient buffers keep the Adam
    schedule and visibility statistics independent of this short adjustment.
    """
    params = (mapper.model.means, mapper.model.features_dc)
    camera = () if pose is None else (pose.rotation, pose.translation)
    # Per-step limits in metres, SH coefficients, radians and metres respectively.
    limits = (0.00025, 0.0025, 0.0003, 0.0005)
    for step in range(budget):
        grads = [torch.zeros_like(p) for p in params + camera]
        before = params[0].new_zeros(())
        for i, (view, sample) in enumerate(views):
            with torch.enable_grad():
                loss = sum(mapper._joint_losses(view, sample, pose if i == 0 else None).values())
                partial = torch.autograd.grad(loss, params if i else params + camera)
            before.add_(loss.detach())
            for grad, part in zip(grads, partial):
                grad.add_(part)
        if not torch.stack([before.isfinite(), *(g.isfinite().all() for g in grads)]).all():
            return step
        originals = [p.clone() for p in params]
        for param, grad, limit in zip(params + camera, grads, limits):
            param.addcdiv_(grad, grad.norm(dim=-1, keepdim=True).clamp_min_(1e-8), value=-limit)
        if pose is not None:
            previous = pose.pose.clone()
            pose.retract(
                torch.cat(camera).cpu().double().numpy(), previous.cpu().double().numpy().copy()
            )
        after = sum(sum(mapper._joint_losses(v, s, None).values()) for v, s in views)
        if not (after.isfinite() & (after < before)):
            for param, original in zip(params, originals):
                param.copy_(original)
            if pose is not None:
                pose.pose.copy_(previous)
                pose.view.camera_to_worlds[0].copy_(previous[:3] * pose.axes)
            return step
    return budget


def _record_pose(index, pose, before, deltas, tracker, mapper):
    """Fold BA into the same world correction used in trajectory replay."""
    after = pose.pose.cpu().double().numpy()
    change = after @ inverse(before)
    deltas[index] = change @ deltas[index]
    if mapper.adjustment:
        for local in mapper.adjustment.poses.values():
            if local.view is pose.view:
                local.pose.copy_(pose.pose)
    if index == len(deltas) - 1:
        # A deferred solve can end on a non-keyframe owned by the latest view.
        delta = tracker.pose.new_tensor(change)
        tracker.pose = delta @ tracker.pose
        if tracker.previous is not None:
            tracker.previous = delta @ tracker.previous


@torch.no_grad()
def apply_correction(places, mapper, tracker, deltas, loops):
    """Transport the map and cameras, then alternate with bounded refinement."""
    deltas = np.array(deltas, dtype=float, copy=True)
    if (
        deltas.shape != (len(places.views), 4, 4)
        or not len(deltas)
        or not np.isfinite(deltas).all()
    ):
        raise ValueError("Expected one finite correction per keyframe")
    if mapper.owner is None:
        mapper.owner = mapper.model.means.new_zeros(len(mapper.model.means), dtype=torch.long)
    stats, scaled = warp(places, mapper, deltas, loops)
    places.move_cameras(deltas, tracker, mapper.adjustment)

    bundle = "loop-ba" in places.experiments
    if bundle:
        stats["graph_ba_steps"] = 0
    views, steps = [], 0
    if scaled or np.max(np.abs(deltas - deltas[0])) > 1e-4 or (bundle and loops):
        views, index = _pair(places, mapper, loops)
        pose = None
        if bundle and index is not None and _overlap(views, places.near_plane):
            pose = LocalPose(*views[0])
            before = places.pose(index)
        if views:
            steps = _refine(mapper, views, 2 if loops else 1, pose)
        if steps and pose is not None:
            _record_pose(index, pose, before, deltas, tracker, mapper)
            stats.update(graph_ba_steps=steps, graph_ba_keyframe=int(index))

    # Keep relative measurements in the local tracking window invariant. Its
    # world frame follows the latest keyframe, including the gravity reference.
    joint = tracker.joint
    if joint is not None:
        for view in joint.views:
            view.pose = deltas[-1] @ view.pose
        joint.world_rotation = deltas[-1, :3, :3] @ joint.world_rotation

    return dict(
        corrections=deltas.tolist(),
        graph_refinement_steps=steps,
        graph_refinement_views=len(views),
        **stats,
    )
