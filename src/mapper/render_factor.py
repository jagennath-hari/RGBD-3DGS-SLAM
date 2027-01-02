"""Local RGB-D information from one frozen Gaussian render at the tracked pose."""

import numpy as np
import torch


def warp_jacobian(u, v, z, dx, dy, intrinsics):
    """Linearize a locally rigid RGB-D image under Pose3 right retraction.

    world_from_camera @ Exp(w, t) moves a fixed surface in camera coordinates
    by p cross w - t. At a fixed pixel, subtract the resulting image flow.
    Axial depth also changes directly as the surface moves along camera Z.
    This local approximation holds appearance, visibility and opacity fixed.
    """
    fx, fy, cx, cy = intrinsics
    x, y = (u - cx) / fx, (v - cy) / fy
    zero, inv = torch.zeros_like(z), z.reciprocal()
    du = fx * torch.stack((x * y, -1 - x * x, y, -inv, zero, x * inv), -1)
    dv = fy * torch.stack((1 + y * y, -x * y, -x, zero, -inv, y * inv), -1)
    jac = -dx[..., None] * du[:, None] - dy[..., None] * dv[:, None]
    jac[:, 3, 0] -= y * z
    jac[:, 3, 1] += x * z
    jac[:, 3, 5] -= 1
    return jac


@torch.no_grad()
def normal_equations(rendered, alpha, batch, intrinsics, near_plane):
    """Return H, g, supported pixel count for H delta = -g, or None on low coverage."""
    h, w = alpha.shape
    if min(h, w) < 6:
        return None
    v, u = torch.meshgrid(
        torch.arange(4, h - 1, 8, device=alpha.device),
        torch.arange(4, w - 1, 8, device=alpha.device),
        indexing="ij",
    )
    v, u = v.flatten(), u.flatten()
    predicted = rendered[v, u]
    z = predicted[:, 3]
    observed = batch["depth_image"][v, u]
    rgb = batch["image"][v, u].to(z.dtype) / 255
    residual = predicted - torch.cat((rgb, observed), dim=1)

    # Hold the sampling lattice fixed. Mask occlusion boundaries instead of
    # letting foreground/background differences become large pose derivatives.
    valid = (alpha[v, u] > 0.8) & (z > near_plane) & (observed[:, 0] > near_plane)
    valid &= residual[:, 3].abs() < 0.10 + 0.2 * z
    neighbors = []
    for i, j in ((v, u - 1), (v, u + 1), (v - 1, u), (v + 1, u)):
        sample = rendered[i, j]
        valid &= (alpha[i, j] > 0.8) & ((sample[:, 3] - z).abs() < 0.03 + 0.03 * z)
        neighbors.append(sample)
    left, right, top, bottom = neighbors
    jac = warp_jacobian(
        u.to(z.dtype),
        v.to(z.dtype),
        z.clamp_min(near_plane),
        (right - left) / 2,
        (bottom - top) / 2,
        intrinsics,
    )
    valid &= torch.isfinite(residual).all(1) & torch.isfinite(jac.flatten(1)).all(1)

    # Cauchy IRLS, with one shared color budget for the correlated RGB channels.
    variance = torch.full_like(residual, 0.08**2)
    variance[:, 3] = (0.02 + 0.04 * z).square()
    weight = alpha[v, u, None].square() / (variance + residual.square())
    weight[:, :3] /= 3
    # Cap independent spatial evidence at 64 patches for full image coverage.
    rows = torch.cat((jac, residual[..., None]), dim=-1) * weight.sqrt()[..., None]
    rows = torch.where(valid[:, None, None], rows, 0).reshape(-1, 7).double()
    system = (rows.T @ rows) * (64.0 / len(u))
    # Only a 7x7 block crosses from CUDA to the CPU graph.
    system[6, 6] = valid.sum()
    result = system.cpu().numpy()
    if not np.isfinite(result).all() or result[6, 6] < max(24, 0.05 * len(u)):
        return None
    return result[:6, :6].copy(), result[:6, 6].copy(), int(result[6, 6])


@torch.no_grad()
def render_measurement(model, pose, intrinsics, batch, near_plane, exposure):
    """Render before inserting this frame, with the tracker exposure and optical pose."""
    from gaussian_splatting_slam.raster_tracking import FrozenMap
    from gaussian_splatting_slam.tracking_loss import apply_exposure

    if not len(model.means):
        return None
    scene = FrozenMap(
        model,
        pose,
        intrinsics,
        *batch["image"].shape[:2],
        downsample=1,
        near_plane=near_plane,
        stable_projection=True,
    )
    rgb, depth, alpha = scene.render(pose.new_zeros(6))
    prediction = torch.cat((apply_exposure(rgb, exposure), depth[..., None]), dim=-1)
    return normal_equations(prediction, alpha, batch, intrinsics, near_plane)
