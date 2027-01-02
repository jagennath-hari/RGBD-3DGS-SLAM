"""Apply keyframe graph corrections to the live RGB-D reconstruction."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from places import move_map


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
