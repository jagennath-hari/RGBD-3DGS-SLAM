"""Small differentiable reference for multiscale projected point rendering."""

import torch


def render(xy, z, color, opacity, radius, height, width, *, levels=3):
    """Return premultiplied RGB, expected axial depth and alpha on the native grid.

    Inputs are floating tensors of shape (N, 2), (N,), (N, 3), (N,), (N,).
    Pixel centers have integer coordinates. Radius is in native pixels.
    """
    n = len(xy)
    if min(height, width, levels) < 1:
        raise ValueError("The output dimensions and pyramid depth must be positive")
    if (
        xy.shape != (n, 2)
        or color.shape != (n, 3)
        or any(t.shape != (n,) for t in (z, opacity, radius))
    ):
        raise ValueError("Expected matching per-point arrays")
    if not n:
        return (
            color.new_zeros(height, width, 3),
            z.new_zeros(height, width),
            z.new_zeros(height, width),
        )

    lod = radius.clamp_min(1).log2().clamp_max(levels - 1)
    offsets = xy.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    footprints = xy.new_zeros(n, height, width)
    for level in range(levels):
        blend = (1 - (lod - level).abs()).clamp_min(0)
        rows = torch.where((blend > 0) & (z > 0) & (radius > 0))[0]
        if not len(rows):
            continue
        scale = 1 << level
        h, w = (height + scale - 1) // scale, (width + scale - 1) // scale
        uv = (xy[rows] + 0.5) / scale - 0.5
        taps = uv.floor()[:, None] + offsets
        x, y = taps.long().unbind(-1)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        weights = (1 - (uv[:, None] - taps).abs()).prod(-1) * blend[rows, None]
        cells = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
        layer = xy.new_zeros(len(rows), h * w).scatter_add(1, cells, weights * valid)
        # Nearest reconstruction keeps cell alignment even at odd image sizes.
        native = layer.view(-1, h, w).repeat_interleave(scale, 1).repeat_interleave(scale, 2)
        footprints[rows] += native[:, :height, :width]

    # Blend each point's two levels before compositing. Otherwise a point
    # can occlude itself or a rear fine sample can cover a nearer coarse one.
    order = z.argsort(stable=True)
    a = (opacity[:, None, None] * footprints).clamp(0, 1)[order]
    transmittance = torch.cat((torch.ones_like(a[:1]), 1 - a[:-1])).cumprod(0)
    weights = a * transmittance
    alpha = weights.sum(0)
    rgb = torch.einsum("nhw,nc->hwc", weights, color[order])
    depth = torch.einsum("nhw,n->hw", weights, z[order]) / alpha.clamp_min(
        torch.finfo(z.dtype).tiny
    )
    return rgb, depth, alpha
