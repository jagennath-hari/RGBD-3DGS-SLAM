"""Validate and apply keyframe graph corrections to the live RGB-D reconstruction."""

import os
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from places import move_map


def _validation_errors(original, proposed, sample, near_plane):
    """Compare identical pixels. Losing a previously covered surface costs maximum error."""
    from gaussian_splatting_slam.tracking_loss import apply_exposure

    image, opacity = original
    depth = sample["depth_image"][..., 0].to(image.device)
    rgb = sample["image"].to(image.device) / 255
    valid = (opacity >= 0.8) & torch.isfinite(depth) & (depth > near_plane)
    count = valid.sum()

    def score(packed, alpha):
        color = apply_exposure(packed[..., :3], sample.get("exposure"))
        z = packed[..., 3] / alpha.clamp_min(1e-6)
        photo = (color - rgb).abs().mean(-1) / 0.08
        geometry = (z - depth).abs() / (0.02 + 0.04 * depth)
        cost = photo.clamp_max(3) + geometry.clamp_max(3)
        cost = torch.where(alpha >= 0.5, cost, 6.0)
        finite = torch.isfinite(alpha).all() & torch.isfinite(packed).all()
        mean = torch.where(valid, cost, 0).sum() / count.clamp_min(1)
        return torch.where(finite, mean, float("inf"))

    return torch.stack((count / valid.numel(), score(*original), score(*proposed)))


@torch.no_grad()
def validate_correction(places, mapper, deltas, loops):
    """Render trial geometry without touching live parameters, camera poses or Adam state."""
    from gaussian_splatting_slam.joint_raster import render_joint

    model = mapper.model
    trial = SimpleNamespace(
        means=model.means.clone(),
        quats=model.quats.clone(),
        scales=model.scales,
        opacities=model.opacities,
        features_dc=model.features_dc,
        geometry_logits=getattr(model, "geometry_logits", None),
    )
    modes = os.getenv("SPLAT_EXPERIMENTS", "").split(",")
    if {"selective-sh", "quadratic-sh", "adaptive-sh"}.intersection(modes) and hasattr(
        model, "features_rest"
    ):
        terms = 15 if "adaptive-sh" in modes else 8 if "quadratic-sh" in modes else 3
        trial.features_rest = model.features_rest[:, :terms].clone()
    owner = mapper.owner
    if owner is None:
        owner = model.means.new_zeros(len(model.means), dtype=torch.long)
    move_map(trial, owner, deltas)

    # Always check the newest keyframe, its predecessor and each distinct loop anchor.
    last = len(places.views) - 1
    indices = {last, last - 1, *(edge[0] for edge in loops)}
    samples = {id(v): s for group in (mapper.window, mapper.history) for v, s in group}
    errors = []
    for i in sorted(indices):
        view = places.views[i]
        sample = samples.get(id(view))
        if sample is None:
            return dict(accepted=False, reason="support")
        camera = view.camera_to_worlds
        delta = camera.new_tensor(deltas[i])
        moved = SimpleNamespace(**vars(view))
        moved.camera_to_worlds = delta[:3, :3] @ camera
        moved.camera_to_worlds[..., 3] += delta[:3, 3]
        original = render_joint(model, view, None, mapper.near_plane, packed=True)
        proposed = render_joint(trial, moved, None, mapper.near_plane, packed=True)
        errors.append(_validation_errors(original, proposed, sample, mapper.near_plane))
    support, before, after = torch.stack(errors).cpu().numpy().T
    if not np.isfinite([support, before, after]).all() or min(support) < 0.05:
        return dict(accepted=False, reason="support")
    # Allow raster noise and small tradeoffs between views, but no large local regression.
    accepted = after.mean() <= 1.01 * before.mean() + 0.005 and np.all(
        after <= 1.05 * before + 0.005
    )
    return dict(
        accepted=bool(accepted),
        reason="pass" if accepted else "residual",
        views=len(errors),
        before=float(before.mean()),
        after=float(after.mean()),
    )


def _transport_moments(mapper, deltas):
    """Rotate Adam gradients and the diagonal approximation of their covariance."""
    x, y, z, w = Rotation.from_matrix(deltas[:, :3, :3]).as_quat().T
    # Left quaternion product, in the same wxyz order and sign as move_map.
    left = np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])
    for param, turns in (
        (mapper.model.means, deltas[:, :3, :3]),
        (mapper.model.quats, left.transpose(2, 0, 1)),
    ):
        state = mapper.optimizer.state.get(param)
        if state:
            basis = param.new_tensor(turns)[mapper.owner]
            for name, transform in (("exp_avg", basis), ("exp_avg_sq", basis.square())):
                moment = state[name]
                moment.copy_(torch.einsum("nij,nj->ni", transform, moment))


def _views(places, mapper, loops):
    """Pair the newest view with its loop anchor or the preceding active view."""
    if not mapper.window:
        return []
    selected = [mapper.window[-1]]
    if loops:
        anchor = places.views[loops[-1][0]]
        for collection in (mapper.window, mapper.history):
            pair = next((p for p in reversed(collection) if p[0] is anchor), None)
            if pair is not None:
                view, sample = pair
                device = mapper.model.means.device
                selected.append(
                    (
                        view,
                        dict(
                            sample,
                            image=sample["image"].to(device),
                            depth_image=sample["depth_image"].to(device),
                        ),
                    )
                )
                return selected
    if len(mapper.window) > 1:
        selected.append(mapper.window[-2])
    return selected


def _refine(mapper, views, budget):
    """Take bounded map-only steps, accepting only joint RGB-D loss decreases.

    Keep pose and exposure fixed. Use local gradient buffers so the main Adam
    schedule, visibility statistics, and parameters outside the views stay intact.
    """
    params = (mapper.model.means, mapper.model.features_dc)
    for step in range(budget):
        grads = [torch.zeros_like(p) for p in params]
        before = params[0].new_zeros(())
        for view, sample in views:
            with torch.enable_grad():
                loss = sum(mapper._joint_losses(view, sample, None).values())
                partial = torch.autograd.grad(loss, params)
            before.add_(loss.detach())
            for grad, part in zip(grads, partial):
                grad.add_(part)
        if not torch.stack([before.isfinite(), *(g.isfinite().all() for g in grads)]).all():
            return step
        originals = [p.clone() for p in params]
        # Bound each center by 0.25 mm and its degree-zero SH color by 0.0025.
        for param, grad, limit in zip(params, grads, (0.00025, 0.0025)):
            param.addcdiv_(grad, grad.norm(dim=-1, keepdim=True).clamp_min_(1e-8), value=-limit)
        after = sum(sum(mapper._joint_losses(v, s, None).values()) for v, s in views)
        if not (after.isfinite() & (after < before)):
            for param, original in zip(params, originals):
                param.copy_(original)
            return step
    return budget


@torch.no_grad()
def apply_correction(places, mapper, tracker, deltas, loops):
    """Transport the map and cameras, then alternate with fixed-camera refinement."""
    deltas = np.asarray(deltas)
    if (
        deltas.shape != (len(places.views), 4, 4)
        or not len(deltas)
        or not np.isfinite(deltas).all()
    ):
        raise ValueError("Expected one finite correction per keyframe")
    if mapper.owner is None:
        mapper.owner = mapper.model.means.new_zeros(len(mapper.model.means), dtype=torch.long)
    move_map(mapper.model, mapper.owner, deltas)
    _transport_moments(mapper, deltas)
    places.move_cameras(deltas, tracker, mapper.adjustment)

    # Keep relative measurements in the local tracking window invariant. Its
    # world frame follows the latest keyframe, including the gravity reference.
    joint = tracker.joint
    if joint is not None:
        for view in joint.views:
            view.pose = deltas[-1] @ view.pose
        joint.world_rotation = deltas[-1, :3, :3] @ joint.world_rotation

    # A common rigid transform cannot change reprojection errors.
    views = []
    steps = 0
    if np.max(np.abs(deltas - deltas[0])) > 1e-4:
        views = _views(places, mapper, loops)
        if views:
            steps = _refine(mapper, views, 2 if loops else 1)
    return dict(
        corrections=deltas.tolist(),
        graph_refinement_steps=steps,
        graph_refinement_views=len(views),
    )
