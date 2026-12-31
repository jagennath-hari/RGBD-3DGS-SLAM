"""Rigid pose graph of keyframes, solved with NumPy."""

import numpy as np
from scipy.spatial.transform import Rotation

ROTATION_SIGMA, TRANSLATION_SIGMA = 0.01, 0.02


def inverse(poses):
    out = np.tile(np.eye(4), (*poses.shape[:-2], 1, 1))
    axes = np.swapaxes(poses[..., :3, :3], -1, -2)
    out[..., :3, :3] = axes
    out[..., :3, 3:] = -axes @ poses[..., :3, 3:]
    return out


def skew(v):
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return out - np.swapaxes(out, -1, -2)


def wheel_edges(a, b, wheel, visual, *, support=1.0):
    """Independent camera-frame measurements from a level robot and raw PnP."""
    # OpenCV y points down. Wheels measure x, z and yaw, with a weak level
    # prior keeping the other axes constrained during visual dropouts.
    edges = [(a, b, wheel, (0.05, 0.5, 0.05, 1.0, 0.05, 1.0))]
    if visual is not None:
        # Predicted depth affects visual translation scale much more than rotation.
        weight = np.array([1.0, 1.0, 1.0, 0.15, 0.15, 0.15]) * np.sqrt(support)
        edges.append((a, b, visual, weight))
    return edges


def optimize(poses, edges, iterations=15):
    """Gauss-Newton on world_from_camera poses. The first pose stays fixed.

    An edge (a, b, a_from_b, weight) measures one relative pose. Weight scales
    inverse standard deviations, either uniformly or per axis (rotation xyz,
    translation xyz). Large normalized residuals lose influence.
    """
    poses = np.array(poses, dtype=float)
    n = len(poses)
    a, b = (np.array([edge[k] for edge in edges]) for k in (0, 1))
    measured = inverse(np.array([edge[2] for edge in edges]))
    inv_sigma = np.empty((len(edges), 6))
    for row, edge in zip(inv_sigma, edges):
        row[:] = edge[3]
    inv_sigma /= np.repeat([ROTATION_SIGMA, TRANSLATION_SIGMA], 3)
    for _ in range(iterations):
        relative = inverse(poses[a]) @ poses[b]
        error = measured @ relative
        residual = np.concatenate(
            (Rotation.from_matrix(error[:, :3, :3]).as_rotvec(), error[:, :3, 3]), axis=1
        )
        # Right increments: T <- T [exp(w) | v]. The rotation residual is small
        # at the solution, where its Jacobian is the identity.
        turn = np.swapaxes(relative[:, :3, :3], 1, 2)
        jb = np.zeros((len(a), 6, 6))
        jb[:, :3, :3] = np.eye(3)
        jb[:, 3:, 3:] = error[:, :3, :3]
        ja = np.zeros_like(jb)
        ja[:, :3, :3] = -turn
        ja[:, 3:, :3] = measured[:, :3, :3] @ skew(relative[:, :3, 3])
        ja[:, 3:, 3:] = -measured[:, :3, :3]
        r = residual * inv_sigma
        ja *= inv_sigma[:, :, None]
        jb *= inv_sigma[:, :, None]
        robust = 1 / np.sqrt(1 + (r**2).sum(1))
        system = np.zeros((n, 6, n, 6))
        right = np.zeros((n, 6))
        for i, ji in ((a, ja), (b, jb)):
            np.add.at(right, i, np.einsum("e,eki,ek->ei", robust, ji, r))
            for j, jj in ((a, ja), (b, jb)):
                block = np.einsum("e,eki,ekj->eij", robust, ji, jj)
                np.add.at(system.transpose(0, 2, 1, 3), (i, j), block)
        system = system.reshape(6 * n, 6 * n)[6:, 6:]
        system[np.diag_indices_from(system)] *= 1 + 1e-6
        step = -np.linalg.solve(system, right.ravel()[6:]).reshape(-1, 6)
        poses[1:, :3, 3] += np.einsum("nij,nj->ni", poses[1:, :3, :3], step[:, 3:])
        turned = Rotation.from_matrix(poses[1:, :3, :3]) * Rotation.from_rotvec(step[:, :3])
        poses[1:, :3, :3] = turned.as_matrix()
        if np.abs(step).max() < 1e-4:
            break
    return poses
