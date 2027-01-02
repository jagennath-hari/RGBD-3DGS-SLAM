"""Local RGB-D information from the frozen Gaussian map at the tracked pose."""

import math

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
def raster_jacobian(scene, predicted, v, u, exposure):
    """Differentiate the CUDA raster by centered differences on all six Pose3 axes.

    FrozenMap moves the splats around the camera centre in world axes. A
    positive camera-frame right increment therefore moves them by -R times
    the increment. Its rotation kernel uses normalize([1, delta / 2]).
    Reuse the same detached SH colours and depth tie groups as the tracker.
    """
    from gaussian_splatting_slam.tracking_loss import apply_exposure

    def sample(delta):
        rgb, depth, alpha = scene.render(delta)
        pixels = torch.cat((apply_exposure(rgb[v, u], exposure), depth[v, u, None]), 1)
        return pixels, alpha[v, u]

    # About 1/8 pixel at the optical axis for a surface two metres away.
    angle = 0.125 / max(scene.projection[2:4])
    distance = 2 * angle
    axes = -scene.pose[:3, :3].T
    perturbations = torch.block_diag(axes * (2 * math.tan(angle / 2)), axes * distance)
    stable = torch.ones(len(v), device=v.device, dtype=torch.bool)
    columns = []
    for axis, delta in enumerate(perturbations):
        plus, a = sample(delta)
        minus, b = sample(-delta)
        # A change of visibility or depth ordering can produce a discontinuous
        # jump. Allow 10% of the local variation plus a small absolute floor
        # for flat regions (subpixel RGB and submillimetre depth at 2 m).
        diff = plus - minus
        curvature = (plus + minus - 2 * predicted).abs() - 0.1 * diff.abs()
        stable &= (a > 0.8) & (b > 0.8)
        stable &= (curvature[:, :3].amax(1) < 0.0006) & (
            curvature[:, 3] < 0.0002 * (1 + predicted[:, 3])
        )
        columns.append(diff / (2 * (angle if axis < 3 else distance)))
    return torch.stack(columns, -1), stable


@torch.no_grad()
def normal_equations(rendered, alpha, batch, intrinsics, near_plane, *, scene=None, exposure=None):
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

    valid = (alpha[v, u] > 0.8) & (z > near_plane) & (observed[:, 0] > near_plane)
    valid &= residual[:, 3].abs() < 0.10 + 0.2 * z
    if scene is not None:
        jac, stable = raster_jacobian(scene, predicted, v, u, exposure)
        valid &= stable
    else:
        # The warp assumes all four neighbours lie on the same visible surface.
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
def render_measurement(model, pose, intrinsics, batch, near_plane, exposure, *, direct=False):
    """Render before insertion. Direct mode adds twelve CUDA renders per keyframe."""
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
    return normal_equations(
        prediction,
        alpha,
        batch,
        intrinsics,
        near_plane,
        scene=scene if direct else None,
        exposure=exposure,
    )
