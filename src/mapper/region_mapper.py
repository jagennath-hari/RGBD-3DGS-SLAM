"""Connect persistent feature memory to the pinned mapper's Gaussian rows."""

import numpy as np
import torch
from torch.nn.functional import normalize

from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.tracking_raster import raster_features
from regions import RegionMap, components, project_visible
from stream import FEATURE_SHAPE


class FeatureMemory:
    """Unit descriptors with bounded evidence, separate from the RGB-D optimizer."""

    def __init__(self, count, device):
        self.embedding = torch.zeros(count, FEATURE_SHAPE[-1], device=device)
        self.weight = torch.zeros(count, device=device)

    def resize(self, keep, added, parents=None, split_count=0):
        if parents is None:
            features = self.embedding.new_zeros(added, self.embedding.shape[1])
            weights = self.weight.new_zeros(added)
        else:
            features, weights = self.embedding[parents], self.weight[parents]
            weights[:2 * split_count] *= 0.5
        self.embedding = torch.cat((self.embedding[keep], features))
        self.weight = torch.cat((self.weight[keep], weights))

    def fuse(self, sums, mass):
        """Accept coherent footprint observations and return eligible region voters."""
        length = sums.norm(dim=1)
        coherence = (length / mass.clamp_min(1e-8)).clamp_max(1)
        feature = sums / length.clamp_min(1e-8)[:, None]
        # One large footprint must not outweigh a history of distinct views.
        quality = mass.clamp_max(1) * coherence.square()
        valid = (mass >= 0.1) & (coherence >= 0.65)
        similarity = (feature * self.embedding).sum(dim=1)
        known = self.weight > 0
        conflict = valid & known & (similarity < 0.55)
        accept = valid & ~conflict
        influence = quality * torch.where(known, similarity.clamp(0, 1).square(), 1.0)
        prior = self.weight
        weight = prior + torch.where(accept, influence, 0.0)
        # A contrary view may weaken confidence but cannot write its descriptor.
        # Repeated strong contradictions allow a stale estimate to expire.
        self.weight = (weight - torch.where(conflict, 0.25 * quality, 0.0)).clamp(0, 8)
        delta = torch.where(accept[:, None], feature * influence[:, None], 0.0)
        updated = normalize(self.embedding * prior[:, None] + delta, dim=1)
        self.embedding = torch.where(accept[:, None], updated, self.embedding)
        self.embedding.masked_fill_(self.weight[:, None] == 0, 0)
        return accept

    def pool(self, rows, groups, proposals):
        """Group by current geometry and reject centers across feature boundaries."""
        device = self.embedding.device
        indices = torch.as_tensor(rows, device=device)
        labels = torch.as_tensor(groups, device=device, dtype=torch.long)
        current = torch.as_tensor(proposals, device=device)
        features = self.embedding[indices]
        compatible = (features * current[labels]).sum(dim=1) >= 0.60
        # Cap individual votes so established Gaussians cannot dominate a group.
        weight = self.weight[indices].clamp_max(1) * compatible
        sums = torch.zeros_like(current).index_add_(0, labels, features * weight[:, None])
        return compatible.cpu().numpy(), normalize(sums, dim=1).cpu().numpy()


class RegionMapper(OnlineMapper):
    def initialize(self, points, colors):
        super().initialize(points, colors)
        self.regions = RegionMap(len(points))
        self.memory = FeatureMemory(len(points), self.model.means.device)

    def _resize(self, keep, additions, *, parents=None, split_count=0):
        super()._resize(keep, additions, parents=parents, split_count=split_count)
        added = len(additions["means"])
        self.memory.resize(keep, added, parents, split_count)
        source = None if parents is None else parents.cpu().numpy()
        self.regions.resize(keep.cpu().numpy(), added, source, split_count)

    @torch.no_grad()
    def observe_regions(self, camera, pose, intrinsics, rgb, depth, grid, device_depth):
        patches = torch.tensor(grid, device=device_depth.device, dtype=torch.float32)
        sums, mass = raster_features(self.model, camera, self.near_plane, device_depth, patches)
        accepted = self.memory.fuse(sums, mass)
        labels, proposals = components(rgb, depth, grid)
        rows, groups = project_visible(
            self.model.means.cpu().numpy(), accepted.cpu().numpy(), pose.cpu().numpy(),
            intrinsics, depth, labels,
        )
        compatible, descriptors = self.memory.pool(rows, groups, proposals)
        self.regions.associate(rows[compatible], groups[compatible], descriptors)

    def region_state(self):
        regions = self.regions
        features = np.asarray(list(regions.prototypes.values()), np.float32)
        return dict(
            region_id=torch.from_numpy(regions.ids),
            support=torch.from_numpy(regions.support),
            embedding=self.memory.embedding.half().cpu(),
            feature_weight=self.memory.weight.cpu(),
            prototype_id=torch.tensor(list(regions.prototypes), dtype=torch.int32),
            descriptors=torch.from_numpy(features.reshape(-1, FEATURE_SHAPE[-1])),
        )
