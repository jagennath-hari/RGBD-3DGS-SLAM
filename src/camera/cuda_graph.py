"""Fixed-shape CUDA replay for the pinned UniDepthV2 ViT-L/14 model."""

import torch
import torch.nn.functional as F
from stream import FEATURE_SHAPE, HEIGHT, WIDTH


class SlamGraph:
    """Own the graph, static inputs, constants and buffers until the last replay."""

    def __init__(self, model, fixed_k=None, *, semantics=False):
        from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor
        from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD

        bounds = model.shape_constraints
        padding, padded = get_paddings((HEIGHT, WIDTH), bounds["ratio_bounds"])
        scale, self.shape = get_resize_factor(padded, (bounds["pixels_min"], bounds["pixels_max"]))
        if any(padding) or scale != 1.0 or model.training:
            raise ValueError("CUDA replay requires unpadded batch-one FR3 inference")
        self.model = model
        self.projection = None
        if semantics:
            # A fixed random projection keeps patch descriptors comparable across
            # frames without fitting a basis or perturbing the model's RNG.
            self.projection = torch.randn(
                model.pixel_encoder.encoder.embed_dim,
                FEATURE_SHAPE[-1],
                generator=torch.Generator().manual_seed(42),
            ).cuda()
        self.fixed_k = fixed_k
        if fixed_k is not None:
            from unidepth.utils.camera import Pinhole

            # Match infer(image, camera=K) for the unpadded scale-one graph.
            rays = Pinhole(K=fixed_k.clone()).get_rays((1, *self.shape))
            self.fixed_rays = rays.flatten(2).transpose(1, 2)
        self.mean = torch.tensor(IMAGENET_DATASET_MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_DATASET_STD, device="cuda").view(1, 3, 1, 1)
        self.rgb = torch.zeros((HEIGHT, WIDTH, 3), dtype=torch.uint8, device="cuda")
        decoder = model.pixel_decoder
        camera = decoder.camera_layer

        # The position encoding depends only on shape. Save exactly the one
        # produced by the upstream decoder during the reference inference.
        def save_positions(module, args, kwargs):
            self.pos_embed = kwargs["pos_embed"]

        # Capture on black, then replay a different pattern. A stale graph
        # input would pass a check using only the warm-up frame.
        pattern = torch.arange(self.rgb.numel(), device="cuda").byte().reshape_as(self.rgb)
        hook = camera.register_forward_pre_hook(save_positions, with_kwargs=True)
        try:
            expected = model.infer(pattern.permute(2, 0, 1), camera=fixed_k)
        finally:
            hook.remove()

        # The upstream camera creates a GPU tensor from a Python list every
        # frame. Hoist the image size factors out of capture, never the predictions.
        h, w = self.shape
        focal = 0.7 * (h * h + w * w) ** 0.5
        self.factors = torch.tensor([focal, focal, w, h], device="cuda")
        original = camera.fill_intrinsics
        camera.fill_intrinsics = self.fill_intrinsics
        try:
            for _ in range(2):
                self.predict()
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.predict()
        finally:
            camera.fill_intrinsics = original
        self.rgb.copy_(pattern)
        self.graph.replay()
        torch.testing.assert_close(self.output["depth"], expected["depth"])
        # The upstream camera head reports its own prediction even when
        # given rays. Downstream geometry must use the K that produced rays.
        torch.testing.assert_close(
            self.output["intrinsics"], expected["intrinsics"] if fixed_k is None else fixed_k
        )
        print("CUDA graph captured and verified against eager depth and intrinsics", flush=True)

    def fill_intrinsics(self, x):
        fx, fy, cx, cy = x.unbind(-1)
        return torch.stack((fx.exp(), fy.exp(), cx.sigmoid(), cy.sigmoid()), dim=1) * self.factors

    def predict(self):
        # The TensorRT wrapper already returns only the four last_stack taps.
        image = (self.rgb.permute(2, 0, 1).unsqueeze(0).float() / 255.0 - self.mean) / self.std
        image = F.interpolate(image, self.shape, mode="bilinear", align_corners=False)
        features, tokens = self.model.pixel_encoder(image)
        result = {}
        if self.projection is not None:
            # The tapped encoder returns layers 6, 12, 18, 24 in spatial order.
            patches = features[2][0].float() @ self.projection
            result["features"] = F.normalize(patches, dim=-1).half()
        decoder = self.model.pixel_decoder
        features = decoder.input_adapter([x.contiguous() for x in features])
        if self.fixed_k is None:
            camera_tokens = decoder.camera_token_adapter([x.contiguous() for x in tokens])
            k, rays = decoder.run_camera(
                torch.cat(camera_tokens, dim=1),
                torch.stack(features, dim=-1),
                self.pos_embed,
                self.shape,
                None,
            )
        else:
            k, rays = self.fixed_k, self.fixed_rays
        head = decoder.depth_layer
        with torch.autocast("cuda", dtype=torch.float16):
            outputs, _ = head.process(features, head.embed_rays(rays))
            # Only the final scale reaches depth_proj in the pinned decoder.
            # Confidence, point cloud and the earlier upsampled scales are unused.
            last = head.depth_mlp[-1](outputs[-1].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            low = head.to_depth_lr(last)
            logdepth = head.to_depth_hr(
                F.interpolate(low, self.shape, mode="bilinear", align_corners=True)
            )
        radius = torch.exp(logdepth.float().clip(-8, 8) + 2)
        axial = rays[..., 2].reshape(1, 1, *self.shape) * radius
        depth = F.interpolate(
            axial, (HEIGHT, WIDTH), mode=self.model.interpolation_mode, align_corners=False
        )
        return dict(result, depth=depth, intrinsics=k)

    def __call__(self, image):
        self.rgb.copy_(image.permute(1, 2, 0))
        self.graph.replay()
        return self.output
