"""Consolidate visible-region votes without writing back into the observation history."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

# Neighbours beyond this radius are never evidence, even on a sparse map.
MAX_GAP_M = 0.10
MIN_FRAGMENT = 8
REFRESH_INTERVAL = 6


class SurfaceTracks:
    """Follow consolidated surfaces without feeding display IDs into the codebook."""

    def __init__(self, size):
        self.raw = np.zeros(size, np.int32)
        self.next_id = 1
        self.raw_changes = 0

    def resize(self, keep, added, parents):
        fresh = np.zeros(added, np.int32) if parents is None else self.raw[parents]
        self.raw = np.concatenate((self.raw[keep], fresh))

    def update(self, current, previous):
        """Maximize shared rows under a one-to-one assignment, including splits."""
        shared = (current > 0) & (previous > 0)
        self.raw_changes += int(np.count_nonzero(shared & (self.raw != current)))
        names, index = np.unique(np.r_[0, current], return_inverse=True)
        rows = index.ravel()[1:] - 1
        n = len(names) - 1
        labels = np.zeros(n + 1, dtype=np.int32)
        if shared.any():
            old, cols = np.unique(previous[shared], return_inverse=True)
            m = len(old)
            # Compact pair indices keep memory proportional to observed overlaps.
            pairs, count = np.unique(rows[shared] * m + cols.ravel(), return_counts=True)
            r, c = np.divmod(pairs, m)
            # Ignore incidental contact. A region may keep its original anchor
            # even when there are very few surviving rows.
            old_raw = np.zeros(m, dtype=np.int32)
            old_raw[cols.ravel()] = self.raw[shared]
            keep = (names[r + 1] == old_raw[c]) | (
                (count >= 3)
                & (3 * count >= np.maximum(np.bincount(rows[shared])[r], np.bincount(cols)[c]))
            )
            # Every new group can instead choose a private, fresh identity.
            dummy = np.arange(n)
            graph = csr_matrix(
                (
                    np.r_[count[keep] + 1, np.ones(n)],
                    (np.r_[r[keep], dummy], np.r_[c[keep], m + dummy]),
                ),
                shape=(n, m + n),
            )
            i, j = min_weight_full_bipartite_matching(graph, maximize=True)
            labels[i[j < m] + 1] = old[j[j < m]]
        fresh = np.flatnonzero(labels[1:] == 0) + 1
        labels[fresh] = self.next_id + np.arange(len(fresh))
        self.next_id += len(fresh)
        self.raw = current
        return labels[rows + 1]


def _neighbors(xyz, colors, embeddings):
    n = len(xyz)
    distance, nbr = cKDTree(xyz).query(xyz, k=min(13, n), workers=4)
    distance = distance[:, 1:].astype(np.float32)
    nbr = nbr[:, 1:].astype(np.int32)
    # Adapt to local density on BOTH sides of the boundary. Exclude self
    # explicitly too, since clones can have exactly coincident centers.
    spacing = np.maximum(distance[:, min(5, n - 2)], 0.018)
    limit = np.minimum(MAX_GAP_M, 1.55 * np.minimum(spacing[:, None], spacing[nbr]))
    close = (distance <= limit) & (nbr != np.arange(n)[:, None])
    cosine = np.empty_like(distance)
    # Bound scratch space even for the 60k row map.
    for start in range(0, n, 2048):
        rows = slice(start, start + 2048)
        cosine[rows] = np.einsum("ik,ijk->ij", embeddings[rows], embeddings[nbr[rows]])
    contrast = np.abs(colors[:, None] - colors[nbr]).mean(axis=2)
    contact = close & (cosine > 0.70 + 0.40 * contrast) & (contrast < 0.25)
    weight = np.clip((cosine - 0.55) * 2.5, 0, 1)
    weight *= close * np.exp(-distance / spacing[:, None] - contrast * 3.2)
    weight[contrast > 0.35] = 0
    return nbr, cosine, contact, weight, close


def _join_fragments(ids, support, features, nbr, cosine, contact, previous, colors):
    labels, compact, size = np.unique(ids, return_inverse=True, return_counts=True)
    compact = compact.ravel()
    k = len(labels)
    center = np.zeros((k, features.shape[1]), np.float32)
    np.add.at(center, compact, features)
    center /= np.maximum(1e-6, np.linalg.norm(center, axis=1, keepdims=True))
    # Each border needs several independent pairs. One point touching a
    # different surface cannot bridge two objects, even with similar features.
    row, col = np.where(contact & (ids[:, None] > 0) & (ids[nbr] > 0) & (ids[:, None] != ids[nbr]))
    other = nbr[row, col]
    a, b = compact[row], compact[other]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs, group, count = np.unique(lo * k + hi, return_inverse=True, return_counts=True)
    group = group.ravel()
    u, v = divmod(pairs, k)
    n = len(ids)
    left = np.unique(group * n + np.where(a == lo, row, other)) // n
    right = np.unique(group * n + np.where(a == lo, other, row)) // n
    breadth = np.minimum(np.bincount(left), np.bincount(right))
    border = np.bincount(group, weights=cosine[row, col]) / count
    similarity = np.einsum("ij,ij->i", center[u], center[v])
    small = np.minimum(size[u], size[v])
    keep = (breadth >= 3) & (count >= np.minimum(50, small * 0.28)) & (border >= 0.81)
    # A continuous, low-contrast border can connect fragments that look
    # different globally. Apply stricter checks at high-contrast borders.
    rgb_gap = np.abs(colors[row] - colors[other]).mean(axis=1)
    gap = np.bincount(group, weights=rgb_gap) / count
    threshold = np.where(small >= 80, 0.89, 0.76)
    smooth = (gap < 0.06) & (border >= 0.86) & (breadth >= 5)
    keep &= similarity >= threshold - 0.04 * smooth + 0.06 * (gap > 0.14)

    # Star groups only. Every fragment must match its anchor directly, so a
    # chain of plausible links cannot join two unrelated endpoints.
    confidence = 1 + (support >= 2).astype(np.int32)
    if previous is not None:
        confidence += 2 * (ids == previous)
    strength = np.bincount(compact, weights=confidence)
    anchor = np.arange(k)
    anchored = np.zeros(k, bool)
    score = similarity + border + 0.05 * np.log1p(count)
    candidates = np.flatnonzero(keep)
    for edge in candidates[np.argsort(-score[candidates])]:
        first, second = u[edge], v[edge]
        if strength[second] > strength[first]:
            first, second = second, first
        # An anchor which already has members cannot itself be absorbed.
        if anchor[first] == first and anchor[second] == second and not anchored[second]:
            anchored[first] = True
            anchor[second] = first
    return labels[anchor[compact]]


def _vote(labels, protected, nbr, weight, features, centers):
    """One synchronous pass. Consider only local IDs and abstain on close calls."""
    candidates = labels[nbr]
    votes = weight * (candidates > 0)
    total = votes.sum(axis=1)
    own = (votes * (labels[:, None] == candidates)).sum(axis=1)
    # Skip settled rows. Even a unanimous alternative cannot win here.
    rows = np.flatnonzero(~protected & (total > 0.36) & (own < 0.44 * total))
    candidates, votes = candidates[rows], votes[rows]
    best = np.zeros(len(rows), np.float32)
    second = best.copy()
    winner = np.zeros(len(rows), labels.dtype)
    for candidate in candidates.T:
        mass = (votes * (candidate[:, None] == candidates)).sum(axis=1)
        distinct = candidate != winner
        better = distinct & (mass > best)
        second = np.where(better, best, np.where(distinct, np.maximum(second, mass), second))
        best[better] = mass[better]
        winner[better] = candidate[better]
    similarity = np.einsum("ij,ij->i", features[rows], centers[winner])
    agree = ((votes > 0) & (winner[:, None] == candidates)).sum(axis=1)
    replace = (agree >= 2) & (best > np.maximum(0.36, 0.56 * total[rows]))
    replace &= (similarity > 0.55) & (best > 1.55 * second) & (best > own[rows] + 0.2)
    labels[rows[replace]] = winner[replace]
    labels[rows[~replace & (own[rows] < 0.04) & (total[rows] > 0.5)]] = 0


def consolidate(xyz, colors, features, ids, support, previous=None):
    """Return stable original IDs or zero. Direct observations remain immutable."""
    if len(ids) < 3 or not ids.any():
        return ids.copy()
    nbr, cosine, contact, weight, close = _neighbors(xyz, colors, features)
    merged = _join_fragments(ids, support, features, nbr, cosine, contact, previous, colors)
    # Reserve compact index zero for unknown, even on a fully assigned map.
    names, index, count = np.unique(np.r_[0, merged], return_inverse=True, return_counts=True)
    labels = index.ravel()[1:].astype(np.int32)
    centers = np.zeros((len(names), features.shape[1]), np.float32)
    np.add.at(centers, labels, features)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    protected = (support >= 2) & (ids > 0)
    labels[(count[labels] < MIN_FRAGMENT) & ~protected] = 0
    for _ in range(2):
        _vote(labels, protected, nbr, weight, features, centers)
    labels = names[labels]
    # Keep small, repeatedly observed objects. Suppress isolated provisional IDs.
    _, index, count = np.unique(labels, return_inverse=True, return_counts=True)
    size = count[index.ravel()]
    labels[(size < 3) | ((size < MIN_FRAGMENT) & ~protected)] = 0
    # Veto newly introduced collisions across strong local feature boundaries.
    # A shared anchor can be correct for most of a surface and wrong at an edge.
    conflict = (labels[:, None] > 0) & close[:, :3] & (cosine[:, :3] < 0.35)
    other = nbr[:, :3]
    conflict &= (labels[:, None] == labels[other]) & (ids[:, None] != ids[other])
    revert = conflict.any(axis=1)
    revert[other[conflict]] = True
    labels[revert] = ids[revert]
    return labels
