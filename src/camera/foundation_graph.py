"""Static batch-one CUDA execution for the FoundationGeo camera."""

import torch
from torch.nn.functional import interpolate

from stream import HEIGHT, WIDTH


def sample_grid():
    # Match the pinned solver's nearest-neighbour sample coordinates.
    from foundationgeo.utils.geometry_torch import normalized_view_plane_uv

    uv = normalized_view_plane_uv(WIDTH, HEIGHT, dtype=torch.float32, device="cuda")
    return interpolate(uv.permute(2, 0, 1)[None], (64, 64), mode="nearest").permute(0, 2, 3, 1)


def solve(samples, mask, uv, fixed):
    """Fit one Z offset per frame. A zero fixed focal requests camera estimation.

    Minimize the reprojection residual f * xy / (z + shift) - uv on the
    upstream 64x64 grid. Eliminate f analytically when it is unknown. Include
    its derivative in each Gauss-Newton step. The graph always executes the
    same operations, freezing converged rows via device-side predicates.
    """
    xy = torch.where(mask[..., None], samples[..., :2], 0).double()
    z = torch.where(mask, samples[..., 2], 1).double()
    uv = torch.where(mask[..., None], uv, 0).double()
    fixed = fixed.double()
    calibrated = fixed > 0
    shift = torch.zeros_like(fixed)
    cost = torch.full_like(shift, float("inf"))
    predicted = cost
    done = mask.sum((1, 2)) < 2
    focal = torch.where(calibrated, fixed, 1.0)
    axes = (1, 2, 3)
    for _ in range(10):
        inv = (z + shift[:, None, None]).reciprocal()[..., None]
        projected = xy * inv
        derivative = -projected * inv
        norm = projected.square().sum(axes).clamp_min(1e-20)
        f = torch.where(calibrated, fixed, (projected * uv).sum(axes) / norm)
        scaled = f[:, None, None, None] * projected
        residual = scaled - uv
        df = (derivative * (uv - 2 * scaled)).sum(axes) / norm
        jac = torch.where(calibrated, 0.0, df)[:, None, None, None] * projected - scaled * inv
        error = residual.square().sum(axes)
        # Match the reference LM relative objective tolerance. Divergence or
        # singular inputs are handled by the reference path outside capture.
        converged = ((cost - error).abs() <= 1e-3 * cost) & (predicted <= 1e-3 * cost)
        focal = torch.where(done, focal, f)
        done = done | (converged & cost.isfinite())
        grad = (residual * jac).sum(axes)
        delta = grad / jac.square().sum(axes).clamp_min(1e-20)
        cost, predicted = error, grad * delta
        shift = torch.where(done, shift, shift - delta)
    valid = done & (focal > 0) & focal.isfinite() & shift.isfinite()
    return focal.float(), shift.float(), valid


class FoundationGraph:
    """One fixed RGB buffer and one graph for both supplied and estimated cameras."""

    @torch.inference_mode()
    def __init__(self, predictor, image, camera):
        from foundation_inference import finish, predict

        self.uv = sample_grid()
        self.rgb = torch.empty((HEIGHT, WIDTH, 3), dtype=torch.uint8, device="cuda")
        self.camera = torch.zeros((1, 3, 3), device="cuda")
        self.fallbacks = 0
        stream = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            self._copy(image, camera)
            expected = finish(predict(predictor, self.rgb.permute(2, 0, 1)), camera)
            # Capture with a different image. Verify a real input after replay
            # to catch stale bindings, including feature taps and calibration.
            self.rgb.zero_()
            for _ in range(2):
                self._run(predictor)
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.prediction, self.output, self.valid = self._run(predictor)
            actual = self(image, camera)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], atol=1e-5, rtol=1e-4)
        stream.wait_stream(side)
        print("FoundationGeo CUDA graph verified against eager predictions", flush=True)

    def _copy(self, image, camera):
        if image.shape != (3, HEIGHT, WIDTH) or image.dtype != torch.uint8:
            raise ValueError("FoundationGeo replay expects a 640x480 uint8 RGB frame")
        self.rgb.copy_(image.permute(1, 2, 0))
        if camera is None:
            self.camera.zero_()
        else:
            self.camera.copy_(camera)

    def _run(self, predictor):
        from foundation_inference import predict, finalize, supplied_focal

        frame = predict(predictor, self.rgb.permute(2, 0, 1))
        samples = interpolate(frame["points"].permute(0, 3, 1, 2), (64, 64), mode="nearest")
        mask = interpolate(frame["mask"][:, None].float(), (64, 64), mode="nearest")
        # A missing camera is encoded as zero. Keep both modes in one graph
        # so estimating K from the first five frames does not require recapture.
        calibrated = self.camera[:, 0, 0] > 0
        fixed = torch.where(calibrated, supplied_focal(self.camera.clamp_min(1e-6)), 0.0)
        focal, shift, valid = solve(samples.permute(0, 2, 3, 1), mask[:, 0].bool(), self.uv, fixed)
        return frame, finalize(frame, focal, shift), valid

    @torch.inference_mode()
    def __call__(self, image, camera=None):
        self._copy(image, camera)
        self.graph.replay()
        if not self.valid.item():
            from foundation_inference import finish

            self.fallbacks += 1
            output = finish(self.prediction, camera)
        else:
            output = self.output
        # The next replay overwrites all captured buffers.
        return {key: value.clone() for key, value in output.items()}
