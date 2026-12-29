"""XFeat features matched with LighterGlue."""

import os
import sys

import numpy as np
import torch


class XFeatMatcher:
    def __init__(self):
        folder = os.environ.get("XFEAT_DIR", "/opt/xfeat")
        if not os.path.isdir(os.path.join(folder, "modules")):
            raise FileNotFoundError(f"XFeat not found in {folder}. Set XFEAT_DIR to a checkout.")
        sys.path.insert(0, folder)
        from modules.lighterglue import LighterGlue
        from modules.xfeat import XFeat

        self.extractor = XFeat(top_k=2048)
        self.matcher = LighterGlue()

    def extract(self, rgb):
        image = torch.from_numpy(rgb).to(self.extractor.dev).permute(2, 0, 1)
        return self.extractor.detectAndCompute(image[None].float() / 255)[0]

    @torch.inference_mode()
    def __call__(self, first, second):
        """Return matching (N, 2) pixels in two RGB images."""
        a, b = self.extract(first), self.extract(second)
        nothing = np.empty((0, 2)), np.empty((0, 2))
        if min(len(a["keypoints"]), len(b["keypoints"])) == 0:
            return nothing
        size = torch.tensor([[first.shape[1], first.shape[0]]], device=a["keypoints"].device)
        data = dict(image_size0=size, image_size1=size)
        for i, features in enumerate((a, b)):
            data[f"keypoints{i}"] = features["keypoints"][None]
            data[f"descriptors{i}"] = features["descriptors"][None]
        try:
            pairs = self.matcher(data)["matches"][0]
        except IndexError:
            # Kornia fails when it prunes every keypoint, as on a nearly black frame.
            return nothing
        first, second = a["keypoints"][pairs[:, 0]], b["keypoints"][pairs[:, 1]]
        return first.cpu().numpy().astype(float), second.cpu().numpy().astype(float)
