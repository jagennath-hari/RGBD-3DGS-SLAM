"""Sample front-to-back semantic splats with frozen geometry on the encoder grid."""

from dataclasses import dataclass

import torch
from torch.nn.functional import normalize


@dataclass
class FeatureView:
    patch: torch.Tensor
    row: torch.Tensor
    weight: torch.Tensor
    target: torch.Tensor

    def render(self, embedding):
        image = self.target.new_zeros(self.target.shape)
        return image.index_add(0, self.patch, self.weight[:, None] * embedding[self.row])

    def loss(self, embedding):
        image = self.render(embedding)
        cosine = (normalize(image, dim=1) * self.target).sum(1)
        return (1 - cosine).mean()


@torch.no_grad()
def sample_view(projection, opacity, depth, grid, known):
    """One ray per patch center. Keep only reliable depth-consistent feature mass."""
    h, w, ids, bins, xy, z, conics = projection
    if ids is None:
        return None
    gh, gw, channels = grid.shape
    pixel = torch.arange(gh * gw, device=grid.device)
    y = ((2 * (pixel // gw) + 1) * h) // (2 * gh)
    x = ((2 * (pixel % gw) + 1) * w) // (2 * gw)
    ranges = bins[(y // 16) * ((w + 15) // 16) + x // 16].long()
    size = ranges[:, 1] - ranges[:, 0]
    start = size.cumsum(0) - size
    patch = pixel.repeat_interleave(size)
    offset = torch.arange(len(patch), device=grid.device)
    row = ids[offset + (ranges[:, 0] - start)[patch]].long()
    dx, dy = (xy[row] - torch.stack((x, y), dim=1)[patch]).unbind(1)
    a, b, c = conics[row].unbind(1)
    exponent = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
    alpha = (opacity.flatten()[row] * (-exponent).exp()).clamp_max(0.999)
    alpha = torch.where((exponent >= 0) & (alpha >= 1 / 255), alpha, 0.0)

    # Segmented exclusive product of (1-alpha), including occluders without a
    # descriptor. Accumulate logs in double to avoid drift on the last ray.
    log_t = torch.log1p(-alpha).cumsum(0, dtype=torch.float64)
    prefix = torch.cat((log_t.new_zeros(1), log_t))
    trans = (log_t - prefix[start[patch]]).exp().float()
    before = (prefix[:-1] - prefix[start[patch]]).exp().float()
    measured = depth[y, x][patch]
    residual = (measured - z.flatten()[row]) / (0.03 + 0.06 * measured)
    weight = before * alpha * (1 - residual.square()).clamp_min(0).square()
    valid = (measured > 0) & (trans > 1e-4) & known[row] & (weight > 0)
    mass = grid.new_zeros(len(pixel)).index_add_(0, patch[valid], weight[valid])
    target = grid.reshape(-1, channels)
    use = (mass >= 0.25) & (target.norm(dim=1) > 0.9) & target.isfinite().all(1)
    valid &= use[patch]
    if not valid.any():
        return None
    index = use.long().cumsum(0) - 1
    return FeatureView(index[patch[valid]], row[valid], weight[valid], normalize(target[use], dim=1))


@torch.no_grad()
def refine(embedding, views):
    """Optimize on two views, retaining a step only if it also helps the middle view."""
    if len(views) != 3 or any(v is None or len(v.target) < 32 for v in views):
        return None
    first, check, last = views
    seen = torch.zeros(len(embedding), dtype=torch.bool, device=embedding.device)
    seen[first.row] = True
    shared = torch.zeros_like(seen)
    shared[last.row] = seen[last.row]
    if not shared.any():
        return None
    with torch.enable_grad():
        features = embedding.detach().requires_grad_(True)
        loss = 0.5 * (first.loss(features) + last.loss(features))
        grad, = torch.autograd.grad(loss, features)
    # Bound angular motion to approximately 3 degrees per refresh. A splat
    # visible in a single view cannot overwrite its previous descriptor.
    step = grad / grad.norm(dim=1, keepdim=True).clamp_min(1e-5)
    proposal = torch.where(shared[:, None], normalize(embedding - 0.05 * step, dim=1), embedding)
    before, after = check.loss(embedding), check.loss(proposal)
    trial = 0.5 * (first.loss(proposal) + last.loss(proposal))
    accepted = bool((trial < loss) & (after < before))
    if accepted:
        embedding.copy_(proposal)
    return dict(accepted=accepted, fit=float(loss), fit_trial=float(trial),
                check=float(before), check_trial=float(after))
