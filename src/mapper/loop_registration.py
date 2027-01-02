"""Refine an old_from_current loop edge by rendering disjoint parts of the map."""

from types import SimpleNamespace

import numpy as np
import torch
from gaussian_splatting_slam.raster_tracking import FrozenMap

from pose_graph import inverse


class _Submap:
    """Gaussians near one keyframe, seen from the other keyframe."""

    @torch.no_grad()
    def __init__(self, model, mask, pose, view, batch, near):
        fields = ("means", "quats", "scales", "opacities", "features_dc", "features_rest")
        if hasattr(model, "geometry_logits"):
            fields += ("geometry_logits",)
        subset = SimpleNamespace(
            **{name: getattr(model, name)[mask] for name in fields},
            step=model.step,
            config=model.config,
        )
        depth = batch["depth_image"][..., 0].to(model.means)
        self.scene = FrozenMap(
            subset,
            model.means.new_tensor(pose),
            (view.fx, view.fy, view.cx, view.cy),
            *depth.shape,
            downsample=2,
            near_plane=near,
            stable_projection=True,
        )
        h, w = self.scene.h, self.scene.w
        self.rgb = (
            torch.nn.functional.avg_pool2d(
                batch["image"].to(model.means).permute(2, 0, 1), 2
            ).permute(1, 2, 0)
            / 255
        )
        depth = depth[1 : 2 * h : 2, 1 : 2 * w : 2]
        self.valid = torch.isfinite(depth) & (depth > near)
        self.depth = torch.where(self.valid, depth, 1.0)

    def score(self, delta):
        rgb, depth, opacity = self.scene.render(delta)
        visible = self.valid & (opacity > 0.5)
        photo = (rgb - self.rgb).abs().mean(-1).clamp_max(0.3)
        geometry = (depth / self.depth - 1).abs().clamp_max(0.4)
        # Keep the denominator fixed so hiding difficult observations has a cost.
        cost = torch.where(visible, photo + 0.5 * geometry, 0.5)
        return cost.mean(), visible.float().mean()


def _increments(delta, forward_axes, current_axes, baseline):
    """Convert one camera-frame increment into two FrozenMap world increments.

    For measurement T and local update D, the two poses become A T inv(D)
    and B D inv(T). FrozenMap applies inverse rotations about the initial
    camera center, so the reverse translation includes the rotated baseline.
    """
    w, t = delta[:3], delta[3:]
    # Apply the inverse of the normalized quaternion [1, w/2] to (baseline - t).
    cross = torch.linalg.cross(w, baseline - t)
    offset = (cross - 0.5 * torch.linalg.cross(w, cross)) / (1 + 0.25 * w.dot(w))
    return (
        torch.cat((forward_axes @ w, forward_axes @ t)),
        torch.cat((current_axes @ -w, current_axes @ (-offset - t))),
    )


def _neighborhoods(owner, old, k):
    if owner is None or k - old < 5:
        return None
    split = (old + k) // 2
    left = ((owner - old).abs() <= 5) & (owner <= split)
    right = ((owner - k).abs() <= 5) & (owner > split)
    if min(left.sum().item(), right.sum().item()) < 100:
        return None
    return left, right


@torch.no_grad()
def validate_loops(places, mapper, motion, candidate, loops):
    """Check cross-view agreement between disjoint, rigid keyframe neighborhoods."""
    samples = {id(v): s for v, s in (*mapper.history, *mapper.window)}
    poses = places.graph_poses
    hypotheses = (motion @ poses, candidate @ poses)
    zero = mapper.model.means.new_zeros(6)
    errors = []
    for old, k, *_ in loops:
        masks = _neighborhoods(mapper.owner, old, k)
        if masks is None:
            return dict(accepted=False, reason="support")
        for i, j, mask in ((old, k, masks[0]), (k, old, masks[1])):
            view = places.views[j]
            sample = samples.get(id(view))
            if sample is None:
                return dict(accepted=False, reason="support")
            pair = []
            for corrected in hypotheses:
                # Leave side i untouched and express camera j in its original world frame.
                camera = poses[i] @ inverse(corrected[i]) @ corrected[j]
                scene = _Submap(mapper.model, mask, camera, view, sample, places.near_plane)
                pair.append(torch.stack(scene.score(zero)))
            errors.append(torch.stack(pair))
    scores = torch.stack(errors).cpu().numpy()
    if not np.isfinite(scores).all() or min(scores[:, 1, 1]) < 0.1:
        return dict(accepted=False, reason="support")
    before, after = scores[:, :, 0].T
    # Compare the mean and bound individual regressions so a single good view
    # cannot hide a failed reverse registration. Scores are bounded by 0.5.
    accepted = after.mean() <= before.mean() + 0.001 and np.all(after <= before + 0.01)
    return dict(
        accepted=bool(accepted),
        reason="pass" if accepted else "residual",
        views=len(errors),
        before=float(before.mean()),
        after=float(after.mean()),
    )


@torch.enable_grad()
def register(mapper, views, poses, old, measured, near):
    """Return a refined edge only when both cross-renders improve over PnP."""
    k = len(views) - 1
    samples = {id(v): s for v, s in (*mapper.history, *mapper.window)}
    masks = _neighborhoods(mapper.owner, old, k)
    if masks is None or any(id(views[i]) not in samples for i in (old, k)):
        return None
    left, right = masks
    reverse = inverse(measured)
    forward = _Submap(
        mapper.model, left, poses[old] @ measured, views[k], samples[id(views[k])], near
    )
    backward = _Submap(
        mapper.model, right, poses[k] @ reverse, views[old], samples[id(views[old])], near
    )
    pose = forward.scene.pose
    axes = pose.new_tensor(poses[k, :3, :3])
    baseline = pose.new_tensor(reverse[:3, 3])
    delta = pose.new_zeros(6, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.002, fused=True)
    best = None
    for step in range(6):
        a, b = _increments(delta, pose[:3, :3], axes, baseline)
        x, u = forward.score(a)
        y, v = backward.score(b)
        scores = torch.stack((x, y, u, v)).detach().cpu().numpy()
        if not np.isfinite(scores).all() or min(scores[2:]) < 0.1:
            break
        if step == 0:
            start = scores
            minimum = sum(start[:2])
        elif (scores[:2] < start[:2]).all() and sum(scores[:2]) < minimum:
            best = forward.scene.camera_pose(a)
            minimum = sum(scores[:2])
        if step == 5:
            break
        optimizer.zero_grad(set_to_none=True)
        (x + y).backward()
        if not torch.isfinite(delta.grad).all():
            break
        optimizer.step()
        with torch.no_grad():
            # Trust only local corrections to a well-supported PnP measurement.
            delta.clamp_(-0.01, 0.01)
    return None if best is None else inverse(poses[old]) @ best.double().cpu().numpy()
