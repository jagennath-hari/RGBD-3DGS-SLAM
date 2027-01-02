"""Connect persistent feature memory to the pinned mapper's Gaussian rows."""

import numpy as np
import torch
from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.tracking_raster import _project_tiles, raster_features
from stream import FEATURE_SHAPE
from torch.nn.functional import normalize

from .feature_views import refine, sample_view, select_views
from .patch_groups import associate_centers, footprint_winners, group_patches, pool_associations
from .regions import RegionMap
from .surface_regions import REFRESH_INTERVAL, SurfaceTracks, consolidate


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
            weights[: 2 * split_count] *= 0.5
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
        self.tracks = SurfaceTracks(len(points)) if "region-tracks" in self.experiments else None
        self.last_refresh = 0
        self.region_changes = 0
        self.region_comparisons = 0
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
        if self.tracks is not None:
            self.tracks.resize(keep, added, source)

    @torch.no_grad()
    def observe_regions(self, camera, pose, intrinsics, rgb, grid, device_depth):
        device = device_depth.device
        labels, proposals, patches = group_patches(
            torch.as_tensor(rgb, device=device),
            device_depth,
            torch.as_tensor(grid, device=device),
        )
        # Retain targets only for cameras in the bounded mapper window.
        self.patch_views[id(camera)] = patches
        self.patch_views = {
            id(view): self.patch_views[id(view)]
            for view, _ in self.window
            if id(view) in self.patch_views
        }
        footprint = "footprint-ids" in self.experiments
        sums, mass, *histogram = raster_features(
            self.model,
            camera,
            self.near_plane,
            device_depth,
            patches,
            labels=labels if footprint else None,
            confidence="region-confidence" in self.experiments,
        )
        accepted = self.memory.fuse(sums, mass)
        if footprint:
            rows, groups = footprint_winners(accepted, mass, *histogram)
            rows, groups, descriptors = pool_associations(rows, groups, self.memory, proposals)
        else:
            rows, groups, descriptors = associate_centers(
                self.model.means,
                accepted,
                pose,
                intrinsics,
                device_depth,
                labels,
                self.memory,
                proposals,
            )
        self.regions.associate(rows, groups, descriptors)

    @torch.no_grad()
    def refresh_regions(self, *, force=False):
        # Independent of the raw association state. A wrong grouping can be
        # undone on a later refresh without destroying past feature evidence.
        if (
            not force
            and self.last_refresh
            and self.regions.updates - self.last_refresh < REFRESH_INTERVAL
        ):
            return
        if len(self.window) >= 3 and self.last_refresh != self.regions.updates:
            views = []
            for camera, batch in select_views(self.window):
                grid = self.patch_views.get(id(camera))
                if grid is not None:
                    views.append(
                        sample_view(
                            _project_tiles(self.model, camera, self.near_plane),
                            self.model.opacities.sigmoid(),
                            batch["depth_image"][..., 0],
                            grid,
                            self.memory.weight > 0,
                            adaptive=True,
                        )
                    )
            result = refine(self.memory.embedding, views)
            if result is not None:
                self.refinements.append(result)
        current = consolidate(
            self.model.means.cpu().numpy(),
            (self.model.features_dc * 0.28209479177387814 + 0.5).clamp(0, 1).cpu().numpy(),
            self.memory.embedding.cpu().numpy(),
            self.regions.ids,
            self.regions.support,
            self.surface_ids if self.tracks is None else self.tracks.raw,
        )
        if self.tracks is not None:
            current = self.tracks.update(current, self.surface_ids)
        shared = (current > 0) & (self.surface_ids > 0)
        self.region_comparisons += int(shared.sum())
        self.region_changes += int(np.count_nonzero(shared & (self.surface_ids != current)))
        self.surface_ids = current
        self.last_refresh = self.regions.updates

    def region_summary(self):
        report = self.regions.summary()
        report["feature_refinements"] = self.refinements
        report["id_changes"] = self.region_changes
        report["id_comparisons"] = self.region_comparisons
        if self.tracks is not None:
            report["raw_id_changes"] = self.tracks.raw_changes
            report["raw_id_change_rate"] = (
                self.tracks.raw_changes / self.region_comparisons
                if self.region_comparisons
                else None
            )
        report["id_change_rate"] = (
            self.region_changes / self.region_comparisons if self.region_comparisons else None
        )
        report["contested"] = int(np.count_nonzero(self.regions.evidence))
        report["codebook_entries"] = len(self.regions.prototypes)
        report["direct_regions"] = len(np.unique(self.regions.ids[self.regions.ids > 0]))
        report["direct_assigned"] = report["assigned"]
        report["regions"] = len(np.unique(self.surface_ids[self.surface_ids > 0]))
        report["assigned"] = int(np.count_nonzero(self.surface_ids))
        report["confirmed"] = int(
            np.count_nonzero((self.surface_ids > 0) & (self.regions.support >= 2))
        )
        return report

    def region_state(self):
        regions = self.regions
        # Keep direct IDs for diagnostics. A propagated label is not a new vote.
        ids = self.surface_ids
        labels, index = np.unique(ids, return_inverse=True)
        features = np.zeros((len(labels), FEATURE_SHAPE[-1]), np.float32)
        np.add.at(features, index.ravel(), self.memory.embedding.cpu().numpy())
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
        # Direct and competing IDs index the sparse codebook, whereas the
        # displayed IDs index the separately consolidated surface descriptors.
        code_ids = np.array(sorted(regions.prototypes), dtype=np.int32)
        codes = np.asarray([regions.prototypes[i] for i in code_ids], dtype=np.float16)
        return {
            "code_id": torch.from_numpy(code_ids),
            "code_descriptor": torch.from_numpy(codes.reshape(-1, FEATURE_SHAPE[-1])),
            "region_id": torch.from_numpy(ids),
            "direct_region_id": torch.from_numpy(regions.ids),
            "support": torch.from_numpy(regions.support),
            "alternative_id": torch.from_numpy(regions.alternative),
            "alternative_support": torch.from_numpy(regions.evidence),
            "embedding": self.memory.embedding.half().cpu(),
            "feature_weight": self.memory.weight.cpu(),
            "prototype_id": torch.from_numpy(labels[labels > 0]),
            "descriptors": torch.from_numpy(features[labels > 0]),
        }
