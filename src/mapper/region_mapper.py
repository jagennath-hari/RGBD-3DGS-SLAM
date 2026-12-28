"""Connect the region table to the pinned mapper's Gaussian row lifecycle."""

import numpy as np
import torch

from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.tracking_raster import raster_visibility
from regions import RegionMap
from stream import FEATURE_SHAPE


class RegionMapper(OnlineMapper):
    def initialize(self, points, colors):
        super().initialize(points, colors)
        self.regions = RegionMap(len(points))

    def _resize(self, keep, additions):
        super()._resize(keep, additions)
        self.regions.resize(keep.cpu().numpy(), len(additions["means"]))

    @torch.no_grad()
    def observe_regions(self, camera, pose, intrinsics, rgb, depth, grid):
        visible = raster_visibility(self.model, camera, self.near_plane)
        self.regions.observe(
            self.model.means.cpu().numpy(),
            visible.cpu().numpy(),
            pose.cpu().numpy(),
            intrinsics,
            rgb,
            depth,
            grid,
        )

    def region_state(self):
        regions = self.regions
        features = np.asarray(list(regions.prototypes.values()), np.float32)
        return dict(
            region_id=torch.from_numpy(regions.ids),
            support=torch.from_numpy(regions.support),
            prototype_id=torch.tensor(list(regions.prototypes), dtype=torch.int32),
            descriptors=torch.from_numpy(features.reshape(-1, FEATURE_SHAPE[-1])),
        )
