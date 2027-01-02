"""CUDA patch graph and depth-guided assignment on the Gaussian device."""

import torch
from torch.nn.functional import normalize


def connected(vertices, a, b, join):
    """Parallel union by minimum root, with pointer jumping on both scales."""
    ids = torch.arange(vertices, device=a.device)
    roots = ids.expand(len(join), -1).clone()
    # Disabled edges become self-loops. Never truncate a long, winding component.
    other = torch.where(join, b, a)
    while True:
        for _ in range(6):
            left, right = roots[:, a], roots.gather(1, other)
            roots.scatter_reduce_(1, torch.maximum(left, right), torch.minimum(left, right), "amin")
            roots = roots.gather(1, roots)
        if torch.equal(roots[:, a], roots.gather(1, other)):
            return roots


def samples(rgb, depth, rows, cols):
    h, w = depth.shape
    y = ((2 * torch.arange(rows, device=depth.device) + 1) * h) // (2 * rows)
    x = ((2 * torch.arange(cols, device=depth.device) + 1) * w) // (2 * cols)
    return rgb[y[:, None], x].reshape(-1, 3).float() / 255, depth[y[:, None], x].flatten()


def guided_cells(rgb, depth, shape, color, z):
    """Assign four subcells per patch to nearby centers on the same surface."""
    h, w = shape
    fine_color, fine_z = samples(rgb, depth, 2 * h, 2 * w)
    index = torch.arange(4 * h * w, device=z.device)
    y, x = index // (2 * w), index % (2 * w)
    y0, x0 = y // 2, x // 2
    y1 = (y0 + (y % 2) * 2 - 1).clamp(0, h - 1)
    x1 = (x0 + (x % 2) * 2 - 1).clamp(0, w - 1)
    near = torch.stack((y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1), 1)
    dz = (fine_z[:, None] - z[near]).abs() / (0.025 + 0.05 * fine_z[:, None])
    dc = (fine_color[:, None] - color[near]).abs().mean(-1)
    cost = dz + 3 * dc + z.new_tensor([0, 0.32, 0.32, 0.5])
    valid = (fine_z[:, None] > 0) & (z[near] > 0) & (dz < 1)
    choice = cost.masked_fill(~valid, torch.inf).argmin(1, keepdim=True)
    return near.gather(1, choice).flatten(), valid.any(1)


@torch.no_grad()
def group_patches(rgb, depth, grid):
    """Compute fine and coarse components, then sharpen the raster targets."""
    h, w, d = grid.shape
    nodes = torch.arange(h * w, device=depth.device).view(h, w)
    a = torch.cat((nodes[:-1].flatten(), nodes[:, :-1].flatten()))
    b = torch.cat((nodes[1:].flatten(), nodes[:, 1:].flatten()))
    color, z = samples(rgb, depth, h, w)
    cells, reliable = guided_cells(rgb, depth, (h, w), color, z)
    features = grid.float().view(-1, d)
    contrast = (color[a] - color[b]).abs().mean(1)
    score = (
        (features[a] * features[b]).sum(1) - 0.18 * contrast - 0.65 * (contrast - 0.12).clamp_min(0)
    )
    front = torch.minimum(z[a], z[b])
    adjacent = (front > 0) & (contrast < 0.26) & ((z[a] - z[b]).abs() < 0.025 + 0.05 * front)
    thresholds = features.new_tensor([0.91, 0.83])[:, None]
    roots = connected(h * w, a, b, adjacent & (score > thresholds))
    targets = features
    for labels, fraction in zip(roots, (0.35, 0.25)):
        centers = normalize(torch.zeros_like(features).index_add_(0, labels, features), dim=1)
        pooled = centers[labels]
        similarity = (features * pooled).sum(1)
        coherent = (similarity >= 0.60) & (z > 0)
        size = torch.zeros_like(labels).scatter_add_(0, labels, coherent.long())
        use = coherent & (size[labels] >= 3)
        targets = torch.where(
            (use & (similarity >= 0.8))[:, None],
            targets + fraction * (pooled - features),
            targets,
        )
    labels = torch.where(reliable & use[cells], labels[cells], -1)
    targets = normalize(targets, dim=1)[cells] * reliable[:, None]
    return labels.view(2 * h, 2 * w), centers, targets.view(2 * h, 2 * w, d)


def associate_centers(means, accepted, pose, intrinsics, depth, labels, memory, proposals):
    """Pool projected voters in CUDA before transferring compact evidence to the CPU."""
    fx, fy, cx, cy = intrinsics
    h, w = depth.shape
    xyz = (means - pose[:3, 3]) @ pose[:3, :3]
    x, y, z = xyz.unbind(1)
    u, v = (fx * x / z + cx).floor().long(), (fy * y / z + cy).floor().long()
    inside = accepted & (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
    obs = depth[v, u]
    groups = labels[
        (2 * v + 1) * labels.shape[0] // (2 * h),
        (2 * u + 1) * labels.shape[1] // (2 * w),
    ]
    rows = torch.where(inside & (groups >= 0) & (obs > 0) & ((z - obs).abs() < 0.03 + 0.06 * obs))[
        0
    ]
    return pool_associations(rows, groups[rows], memory, proposals)


def footprint_winners(accepted, mass, labels, votes):
    """Select a clear local majority on the same visible surface as the descriptor."""
    if not labels.shape[1]:
        empty = mass.new_empty((0,), dtype=torch.long)
        return empty, empty
    best, slot = votes.max(dim=1)
    # Don't let one tiny labeled patch speak for a mostly unlabeled footprint.
    # Abstain on full histograms, where additional groups may have been dropped.
    reliable = (
        accepted & (labels[:, -1] < 0) & (best > 0.60 * votes.sum(dim=1)) & (best >= 0.25 * mass)
    )
    rows = torch.where(reliable)[0]
    return rows, labels[rows, slot[rows]].long()


def pool_associations(rows, groups, memory, proposals):
    """Check local votes against multiview descriptors before assigning IDs."""
    compatible, descriptors = memory.pool(rows, groups, proposals)
    pairs = torch.stack((rows, groups), dim=1).cpu().numpy()[compatible]
    return pairs[:, 0], pairs[:, 1], descriptors
