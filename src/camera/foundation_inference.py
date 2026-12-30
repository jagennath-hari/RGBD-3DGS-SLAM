"""Batch-one FoundationGeo 1.1 inference for axial depth and optional feature taps."""

import torch
import torch.nn.functional as F

from stream import HEIGHT, WIDTH


_ASPECT = WIDTH / HEIGHT
_DIAGONAL = (1 + _ASPECT**2) ** 0.5


def _length(x):
    return (x * x).sum(-1, keepdim=True).clamp_min(1e-8).sqrt()


def _correct_rays(points, angles):
    """Apply FoundationGeo's two tangent offsets without host-created axis tensors."""
    radius = _length(points)
    ray = points / radius
    use_z = ray[..., 1].abs() > 0.95
    axis = torch.stack((torch.zeros_like(use_z), ~use_z, use_z), dim=-1).to(ray.dtype)
    u = torch.cross(axis, ray, dim=-1)
    u = u / _length(u)
    v = torch.cross(ray, u, dim=-1)
    v = v / _length(v)
    du, dv = (0.0523598 * angles.tanh()).split(1, dim=-1)
    adjusted = ray + du * u + dv * v
    return radius * (adjusted / _length(adjusted))


@torch.inference_mode()
def predict(predictor, image):
    """GPU-only forward pass. Keep corrected rays for the one required camera fit."""
    model = predictor.model
    predictor.features = None
    image = image.to(device="cuda", dtype=torch.float32).div(255).unsqueeze(0)
    scale = (predictor.spec.tokens * 16**2 / (HEIGHT * WIDTH)) ** 0.5
    h, w = int(HEIGHT * scale), int(WIDTH * scale)
    with torch.autocast("cuda", dtype=torch.float16):
        rgb = F.interpolate(image, (h, w), mode="bicubic", align_corners=False, antialias=True)
        rgb = (rgb - model.image_mean) / model.image_std
        patches = F.interpolate(
            rgb, (h // 16 * 16, w // 16 * 16), mode="bilinear", align_corners=False, antialias=True
        )
        taps = model.backbone.get_intermediate_layers(
            patches, n=model.intermediate_layers, return_class_token=True
        )
        raw, mask, log_scale, angles = model.head(taps, rgb)

    # The pinned model interpolates FP16 decoder outputs in FP32 before ray correction.
    def resize(tensor):
        return F.interpolate(tensor.float(), (HEIGHT, WIDTH), mode="bilinear", align_corners=False)

    points = model._remap_points(resize(raw).movedim(1, -1).contiguous())
    offsets = resize(angles).movedim(1, -1).contiguous()
    result = dict(
        points=_correct_rays(points, offsets),
        mask=resize(mask)[:, 0].sigmoid() > model.mask_threshold,
        scale=resize(log_scale)[:, 0].exp(),
    )
    if predictor.semantics:
        if predictor.features is None:
            raise RuntimeError("FoundationGeo did not emit patch features")
        result["features"] = predictor.features
    return result


def supplied_focal(camera):
    """Horizontal field of view expressed as focal length in half-diagonal units."""
    if camera is None:
        return None
    fov = torch.rad2deg(2 * torch.atan((WIDTH / 2) / camera[:, 0, 0]))
    return (_ASPECT / _DIAGONAL) / torch.tan(torch.deg2rad(fov.float()) / 2)


@torch.inference_mode()
def finalize(prediction, focal, shift):
    """Apply the fit along Z only. The mapper retains any external calibration."""
    depth = (prediction["points"][..., 2] + shift[:, None, None]) * prediction["scale"]
    valid = prediction["mask"] & torch.isfinite(depth) & (depth > 0)
    fy = focal / 2 * _DIAGONAL
    fx = fy / _ASPECT
    zero, one = torch.zeros_like(focal), torch.ones_like(focal)
    k = torch.stack(
        (
            fx * WIDTH,
            zero,
            one * (WIDTH / 2),
            zero,
            fy * HEIGHT,
            one * (HEIGHT / 2),
            zero,
            zero,
            one,
        ),
        dim=-1,
    ).reshape(-1, 3, 3)
    result = dict(depth=torch.where(valid, depth, 0.0).unsqueeze(1), intrinsics=k)
    if "features" in prediction:
        result["features"] = prediction["features"]
    return result


def finish(prediction, camera=None):
    """Reference CPU fit, omitting the unused pre-correction fit and point clouds."""
    from foundationgeo.model.v1 import recover_focal_shift

    focal, shift = recover_focal_shift(
        prediction["points"], prediction["mask"], focal=supplied_focal(camera)
    )
    return finalize(prediction, focal, shift)


def infer(predictor, image, camera=None):
    return finish(predict(predictor, image), camera)
