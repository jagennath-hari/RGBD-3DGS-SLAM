"""Apply the backward half of a two-view depth correction to its owning keyframe."""

import numpy as np
import torch


@torch.no_grad()
def deform_keyframe(mapper, places, scale):
    """Preserve projected footprints, row order and the semantic IDs of visible splats."""
    camera, sample = mapper.window[-1]
    if camera is not places.views[-1]:
        raise RuntimeError("Depth correction has no matching keyframe")
    depth = sample["depth_image"][..., 0]
    h, w = depth.shape
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    field = torch.as_tensor(scale, device=depth.device, dtype=depth.dtype).expand(h, w)
    model = mapper.model
    if mapper.owner is None:
        if mapper.keyframes != 1:
            raise RuntimeError("Missing Gaussian ownership")
        rows = torch.arange(len(model.means), device=depth.device)
    else:
        rows = torch.where(mapper.owner == mapper.keyframes - 1)[0]
    pose = camera.camera_to_worlds[0]
    center = pose[:, 3]
    xyz = (model.means[rows] - center) @ pose[:, :3] * pose.new_tensor([1, -1, -1])
    x, y, z = xyz.unbind(1)
    u = (camera.fx.flatten()[0] * x / z + camera.cx.flatten()[0]).floor().long()
    v = (camera.fy.flatten()[0] * y / z + camera.cy.flatten()[0]).floor().long()
    visible = (z > places.near_plane) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
    expected = depth[v, u]
    visible &= torch.isfinite(expected) & (expected > 0)
    visible &= (expected - z).abs() < 0.03 + 0.08 * expected
    factor = field[v, u]
    visible &= factor != 1
    rows = rows[visible]
    factor = factor[visible, None]
    model.means[rows] = center + (model.means[rows] - center) * factor
    log_factor = factor.log()
    model.scales[rows] += log_factor
    # Pixel pitch is stored in log metres. Keep its ratio to the splat size
    # fixed through a depth correction. Unobserved rows remain at +inf.
    sampling_floor = getattr(mapper, "sampling_floor", None)
    if sampling_floor is not None:
        sampling_floor.minimum[rows] += log_factor
    for param in (model.means, model.scales):
        state = mapper.optimizer.state.get(param, {})
        for name in ("exp_avg", "exp_avg_sq"):
            if name in state:
                state[name][rows] = 0
    if mapper.density is not None:
        mapper.density.stats[rows, :3] = 0
        if getattr(mapper.density, "detail", None) is not None:
            mapper.density.detail[rows] = 0

    sample["depth_image"] = (depth * field)[..., None]
    sample.pop("observed", None)
    features = places.features[-1]
    x, y = features["keypoints"].round().long().cpu().numpy().T
    points = features["points"]
    points *= np.broadcast_to(scale, (h, w))[y, x, None]
    features["valid"] = np.isfinite(points[:, 2]) & (points[:, 2] > places.near_plane)
    return len(rows)
