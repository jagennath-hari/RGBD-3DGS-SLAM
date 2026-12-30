"""Connect persistent feature memory to the pinned mapper's Gaussian rows."""

import numpy as np
import torch
from torch.nn.functional import normalize

from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.tracking_raster import _project_tiles, raster_features
from feature_views import refine, sample_view
from regions import RegionMap, project_visible, region_targets
from surface_regions import REFRESH_INTERVAL, consolidate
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
        self.surface_ids = np.zeros(len(points), np.int32)
        self.last_refresh = 0
        self.patch_views = {}
        self.refinements = []
        self.memory = FeatureMemory(len(points), self.model.means.device)

    def _resize(self, keep, additions, *, parents=None, split_count=0):
        super()._resize(keep, additions, parents=parents, split_count=split_count)
        added = len(additions["means"])
        self.memory.resize(keep, added, parents, split_count)
        source = None if parents is None else parents.cpu().numpy()
        keep = keep.cpu().numpy()
        self.regions.resize(keep, added, source, split_count)
        fresh = np.zeros(added, np.int32) if source is None else self.surface_ids[source]
        self.surface_ids = np.concatenate((self.surface_ids[keep], fresh))

    @torch.no_grad()
    def observe_regions(self, camera, pose, intrinsics, rgb, depth, grid, device_depth):
        labels, proposals, targets = region_targets(rgb, depth, grid)
        patches = torch.tensor(targets, device=device_depth.device, dtype=torch.float32)
        # Retain targets only for cameras in the bounded mapper window.
        self.patch_views[id(camera)] = patches
        self.patch_views = {id(view): self.patch_views[id(view)] for view, _ in self.window
                            if id(view) in self.patch_views}
        sums, mass = raster_features(self.model, camera, self.near_plane, device_depth, patches)
        accepted = self.memory.fuse(sums, mass)
        rows, groups = project_visible(
            self.model.means.cpu().numpy(), accepted.cpu().numpy(), pose.cpu().numpy(),
            intrinsics, depth, labels,
        )
        compatible, descriptors = self.memory.pool(rows, groups, proposals)
        self.regions.associate(rows[compatible], groups[compatible], descriptors)

    @torch.no_grad()
    def refresh_regions(self, *, force=False):
        # Independent of the raw association state. A wrong grouping can be
        # undone on a later refresh without destroying past feature evidence.
        if not force and self.last_refresh and self.regions.updates - self.last_refresh < REFRESH_INTERVAL:
            return
        if len(self.window) >= 3 and self.last_refresh != self.regions.updates:
            views = []
            for camera, batch in list(self.window)[-3:]:
                grid = self.patch_views.get(id(camera))
                if grid is not None:
                    views.append(sample_view(
                        _project_tiles(self.model, camera, self.near_plane),
                        self.model.opacities.sigmoid(), batch["depth_image"][..., 0],
                        grid, self.memory.weight > 0,
                    ))
            result = refine(self.memory.embedding, views)
            if result is not None:
                self.refinements.append(result)
        self.surface_ids = consolidate(
            self.model.means.cpu().numpy(),
            (self.model.features_dc * 0.28209479177387814 + 0.5).clamp(0, 1).cpu().numpy(),
            self.memory.embedding.cpu().numpy(),
            self.regions.ids, self.regions.support, self.surface_ids,
        )
        self.last_refresh = self.regions.updates

    def region_summary(self):
        report = self.regions.summary()
        report["feature_refinements"] = self.refinements
        report["direct_regions"] = report["regions"]
        report["direct_assigned"] = report["assigned"]
        report["regions"] = len(np.unique(self.surface_ids[self.surface_ids > 0]))
        report["assigned"] = int(np.count_nonzero(self.surface_ids))
        report["confirmed"] = int(np.count_nonzero((self.surface_ids > 0) & (self.regions.support >= 2)))
        return report

    def region_state(self):
        regions = self.regions
        # Keep direct IDs for diagnostics. A propagated label is not a new vote.
        ids = self.surface_ids
        labels, index = np.unique(ids, return_inverse=True)
        features = np.zeros((len(labels), FEATURE_SHAPE[-1]), np.float32)
        np.add.at(features, index.ravel(), self.memory.embedding.cpu().numpy())
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
        return dict(
            region_id=torch.from_numpy(ids),
            direct_region_id=torch.from_numpy(regions.ids),
            support=torch.from_numpy(regions.support),
            embedding=self.memory.embedding.half().cpu(),
            feature_weight=self.memory.weight.cpu(),
            prototype_id=torch.from_numpy(labels[labels > 0]),
            descriptors=torch.from_numpy(features[labels > 0]),
        )
