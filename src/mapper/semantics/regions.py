"""Class-agnostic surface regions. Only visible Gaussians vote on keyframes."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def components(rgb, depth, grid, *, threshold=0.83):
    """Connect neighboring patches across compatible features and continuous surfaces."""
    h, w = grid.shape[:2]
    y, x = np.indices((h, w))
    v = ((y + 0.5) * depth.shape[0] / h).astype(int)
    u = ((x + 0.5) * depth.shape[1] / w).astype(int)
    z = depth[v, u].ravel()
    color = rgb[v, u].reshape(-1, 3).astype(np.float32) / 255
    patches = grid.reshape(h * w, -1).astype(np.float32)
    indices = np.arange(h * w).reshape(h, w)
    a = np.concatenate((indices[:-1].ravel(), indices[:, :-1].ravel()))
    b = np.concatenate((indices[1:].ravel(), indices[:, 1:].ravel()))
    similarity = np.sum(patches[a] * patches[b], axis=1)
    contrast = np.abs(color[a] - color[b]).mean(axis=1)
    front = np.minimum(z[a], z[b])
    adjacent = (front > 0) & (np.abs(z[a] - z[b]) < 0.025 + 0.05 * front)
    join = adjacent & (similarity - 0.25 * contrast > threshold)
    edges = csr_matrix(
        (np.ones(join.sum(), bool), (a[join], b[join])), shape=(h * w, h * w)
    )
    count, labels = connected_components(edges, directed=False)
    sums = np.zeros((count, patches.shape[1]), np.float32)
    np.add.at(sums, labels, patches)
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    descriptors = sums / np.maximum(norms, 1e-8)
    # Local links can form a chain across a large surface. Reject patches
    # inconsistent with their component before propagating any identity.
    coherent = np.sum(patches * descriptors[labels], axis=1) >= 0.60
    sizes = np.bincount(labels[coherent], minlength=count)
    labels[~coherent | (sizes[labels] < 3)] = -1
    return labels.reshape(h, w), descriptors


def region_targets(rgb, depth, grid):
    """Pool features inside coherent fine and coarse masks, preserving boundary patches."""
    labels, proposals = components(rgb, depth, grid)
    fine, local = components(rgb, depth, grid, threshold=0.91)
    patches = grid.astype(np.float32)
    targets = patches.copy()
    # Never pool across missing depth, ambiguous masks or a weak feature match.
    for groups, descriptors, fraction in (
        (fine, local, 0.35),
        (labels, proposals, 0.25),
    ):
        pooled = descriptors[groups.clip(min=0)]
        valid = (groups >= 0) & ((patches * pooled).sum(axis=2) >= 0.8)
        targets[valid] += fraction * (pooled[valid] - patches[valid])
    targets /= np.maximum(np.linalg.norm(targets, axis=2, keepdims=True), 1e-8)
    return labels, proposals, targets


def project_visible(means, visible, pose, intrinsics, depth, labels):
    """Project contributing Gaussian centers with the refined world-from-CV pose."""
    fx, fy, cx, cy = intrinsics
    h, w = depth.shape
    rows = np.flatnonzero(visible.reshape(-1))
    xyz = (means[rows] - pose[:3, 3]) @ pose[:3, :3]
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    rows = rows[valid]
    x, y, z = xyz[valid].T
    u = np.floor(fx * x / z + cx).astype(int)
    v = np.floor(fy * y / z + cy).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v = u[inside], v[inside]
    observed = depth[v, u]
    # Match the pixel-center lookup in the CUDA footprint accumulator.
    match = labels[
        (2 * v + 1) * labels.shape[0] // (2 * h),
        (2 * u + 1) * labels.shape[1] // (2 * w),
    ]
    valid = (
        (match >= 0)
        & (observed > 0)
        & (np.abs(z[inside] - observed) < 0.03 + 0.06 * observed)
    )
    return rows[inside][valid], match[valid]


class RegionMap:
    """Sparse two-entry codebook per Gaussian with shared region descriptors."""

    def __init__(self, count):
        self.ids = np.zeros(count, np.int32)
        self.support = np.zeros(count, np.uint8)
        self.alternative = np.zeros_like(self.ids)
        self.evidence = np.zeros_like(self.support)
        self.prototypes = {}
        self.next_id = 1
        self.updates = 0
        self.reobserved = 0
        self.agreed = 0

    def resize(self, keep, added, parents=None, split_count=0):
        # Parent indices refer to the old table, including retired split rows.
        def resized(values, *, discount=False):
            extra = (
                np.zeros(added, values.dtype) if parents is None else values[parents]
            )
            if discount:
                children = extra[: 2 * split_count]
                children[:] = (children + 1) // 2
            return np.concatenate((values[keep], extra))

        self.ids = resized(self.ids)
        self.support = resized(self.support, discount=True)
        self.alternative = resized(self.alternative)
        self.evidence = resized(self.evidence, discount=True)
        self._compact()

    def _compact(self):
        active = np.unique(np.concatenate((self.ids, self.alternative)))
        self.prototypes = {i: self.prototypes[i] for i in active if i}

    def _vote(self, indices, region):
        old = self.ids[indices]
        agree = (old == region) | (old == 0)
        positive, negative = indices[agree], indices[~agree]
        # Recover a retired identity only after independent observations.
        reinforced = self.alternative[positive] == region
        votes = np.where(reinforced, self.evidence[positive], self.support[positive])
        self.ids[positive] = region
        self.support[positive] = np.minimum(8, votes + 1)
        self.alternative[positive] = self.evidence[positive] = 0
        if not len(negative):
            return
        # Repeated observations of the SAME competitor must beat the incumbent.
        # Unrelated boundary fragments cannot jointly erase a stable identity.
        repeat = self.alternative[negative] == region
        self.evidence[negative] = np.where(
            repeat, np.minimum(8, self.evidence[negative] + 1), 1
        )
        self.alternative[negative] = region
        weaken = negative[repeat | (self.support[negative] <= 2)]
        self.support[weaken] -= 1
        self.ids[weaken[self.support[weaken] == 0]] = 0

    def associate(self, rows, groups, descriptors):
        """Vote on spatial overlap using the fused descriptor of each component."""
        self.updates += 1
        if not len(rows):
            return
        order = np.argsort(groups)
        cuts = np.flatnonzero(np.diff(groups[order])) + 1
        # Evaluate matches against the previous keyframe. Many small fragments
        # in one image must not drag a prototype through several appearances.
        updates = {}
        for block in np.split(order, cuts):
            if len(block) < 3:
                continue
            indices = rows[block]
            feature = descriptors[groups[block[0]]]
            if not feature.any():
                continue
            old = self.ids[indices]
            known = old[old > 0]
            candidates, counts = np.unique(known, return_counts=True)
            if candidates.size:
                # A previously merged component may overlap several now distinct
                # objects. Only compatible identities may vote to keep a patch.
                scores = np.asarray([self.prototypes[i] @ feature for i in candidates])
                compatible = scores >= 0.78
                candidates, counts = candidates[compatible], counts[compatible]
            if candidates.size:
                winner = counts.argmax()
                region = int(candidates[winner])
                if counts[winner] < max(3, 0.60 * counts.sum()):
                    continue
                updates.setdefault(region, []).append((len(block), feature))
                self.reobserved += len(known)
                self.agreed += int(counts[winner])
            else:
                # Reuse a pending hypothesis across keyframes rather than
                # allocating a different challenger on every disagreement.
                pending = self.alternative[indices]
                choices, seen = np.unique(pending[pending > 0], return_counts=True)
                if (
                    len(choices)
                    and seen.max() >= max(3, 0.6 * seen.sum())
                    and self.prototypes[choices[seen.argmax()]] @ feature >= 0.78
                ):
                    region = int(choices[seen.argmax()])
                else:
                    region = self.next_id
                    self.next_id += 1
                    self.prototypes[region] = feature
            self._vote(indices, region)
        for region, observations in updates.items():
            # Update once using the fragment with the most geometric support.
            _, feature = max(observations, key=lambda item: item[0])
            feature = 0.95 * self.prototypes[region] + 0.05 * feature
            self.prototypes[region] = feature / np.linalg.norm(feature)
        self._compact()

    def summary(self):
        return {
            "updates": self.updates,
            "regions": len(self.prototypes),
            "assigned": int(np.count_nonzero(self.ids)),
            "confirmed": int(np.count_nonzero(self.support >= 2)),
            "matched_votes": self.reobserved,
            "agreement": self.agreed / self.reobserved if self.reobserved else None,
        }
