"""Recognize places seen before and move the keyframes and the map to agree with them."""

import os
from functools import partial

import numpy as np
import torch
from gaussian_splatting_slam.online import OnlineMapper
from scipy.spatial.transform import Rotation

from orb_pnp import solve_motion
from options import GRAPH_VALIDATORS
from pose_graph import inverse, optimize, wheel_edges

# A revisit needs far more support than two consecutive frames do.
MIN_INLIERS = 100
CANDIDATES = 3
# Two matched images give a noisier pose than tracking on the map. Below this
# disagreement a revisit confirms the current pose instead of correcting it.
# The error of a match grows with the distance between the two views.
MAX_SHIFT_M, MAX_SHIFT_RATIO, MAX_TURN_DEG = 0.10, 0.2, 5.0


def cycle_weight(forward, backward):
    """Scale inverse standard deviations by the rotation and translation cycle errors."""
    if backward is None:
        return np.repeat([0.25, 0.1], 3)
    cycle = backward @ forward
    angle = Rotation.from_matrix(cycle[:3, :3]).magnitude()
    shift = np.linalg.norm(cycle[:3, 3])
    return np.repeat(1 / np.hypot(1, [angle / np.radians(3), shift / 0.05]), 3)


class OwnedMapper(OnlineMapper):
    """Remember which keyframe created each Gaussian. Clones and splits keep the parent's."""

    owner = None
    replay_until = 0
    replay_targets = ()
    replay_steps = 0

    render_input = None
    render_factor = None

    def _select_keyframe(self, camera, batch):
        selected = super()._select_keyframe(camera, batch)
        self.render_factor = None
        # Freeze the map before extend() inserts pixels from this keyframe.
        if selected and self.render_input is not None and self.model is not None:
            from render_factor import render_measurement

            pose, intrinsics = self.render_input
            value = render_measurement(
                self.model, pose, intrinsics, batch, self.near_plane, batch.get("exposure")
            )
            if value is not None:
                self.render_factor = (pose.detach().double().cpu().numpy(), *value)
        return selected

    def _history_views(self):
        """Reserve one history slot for a fixed loop anchor during joint adjustment."""
        selected = super()._history_views()
        if self.step >= self.replay_until or not self.replay_targets or not selected:
            return selected
        target = self.replay_targets[self.step % len(self.replay_targets)]
        self.replay_steps += 1
        if all(other is not target for other in selected):
            selected[-1] = target
        return selected

    @torch.no_grad()
    def _resize(self, keep, additions, *, parents=None, split_count=0):
        super()._resize(keep, additions, parents=parents, split_count=split_count)
        if self.owner is None:
            self.owner = torch.zeros(len(keep), dtype=torch.long, device=keep.device)
        if parents is None:
            added = self.owner.new_full((len(additions["means"]),), self.keyframes - 1)
        else:
            added = self.owner[parents]
        self.owner = torch.cat((self.owner[keep], added))


class PlaceMemory:
    """Keep the features of every keyframe and the relative poses measured between them."""

    def __init__(self, matcher, near_plane, *, splat_graph=False):
        self.near_plane = near_plane
        self.matcher = matcher
        self.views = []
        self.features = []
        self.steps = []
        self.odometry = []
        self.revisits = []
        self.held_matches = {}
        self.depth_views = []
        self.wheel_steps = []
        self.adjacent = None
        self.uncertain = False
        self.experiments = {
            "register",
            "confidence",
            "overlap",
            "triangulated-depth",
            "landmark-graph",
            *GRAPH_VALIDATORS,
        } & set(os.getenv("SPLAT_EXPERIMENTS", "").split(","))

        self.graph = None
        if splat_graph:
            from keyframe_graph import KeyframeGraph

            self.graph = KeyframeGraph()
            self.experiments.add("confidence")

    def update(self, mapper, tracker, view, rgb, depth, entry):
        """Process one mapped frame. Return what to add to its log entry."""
        if "overlap" in self.experiments:
            entry["overlap_steps"] = mapper.replay_steps
            mapper.replay_steps = 0
        # A step across a pose without PnP or refinement is less certain.
        self.uncertain |= entry.get("tracking_skipped", False) or not entry.get("pnp_used", True)
        if not entry["keyframe"]:
            return {}
        wheels = getattr(tracker, "wheels", None)
        uncertain = self.uncertain
        measurements = None
        if self.graph is None and wheels is not None:
            measurements = wheels.keyframe_measurements()
        before = len(self.revisits)
        deltas, revisits = self.observe(
            view, rgb, depth, entry["intrinsics"], mapper.window, measurements, mapper=mapper
        )
        if self.graph is not None:
            from graph_correction import apply_correction, validate_correction

            wheel = tracker.joint.keyframe_measurement() if tracker.joint is not None else None
            validate = None
            if "validate-graph" in self.experiments:
                validate = partial(validate_correction, self, mapper)
            loop_validator = None
            if "validate-loops" in self.experiments:
                from loop_registration import validate_loops

                loop_validator = partial(validate_loops, self, mapper)
            elif "validate-xfeat" in self.experiments:
                from xfeat_validation import validate_xfeat

                loop_validator = partial(validate_xfeat, self.graph_poses, self.held_matches)
            elif "validate-fusion" in self.experiments:
                from loop_depth import depth_view
                from xfeat_validation import validate_fusion

                # Freeze observations before graph corrections. Preserve gaps in
                # wheel coverage and consume the keyframe measurement only once.
                self.depth_views.append(depth_view(depth, entry["intrinsics"], self.near_plane))
                self.wheel_steps.append(wheel)
                loop_validator = partial(
                    validate_fusion,
                    self.graph_poses,
                    self.held_matches,
                    self.depth_views,
                    self.wheel_steps,
                )
            tracks = self._tracks() if self.adjacent is not None else None
            deltas, stats = self.graph.update(
                self.graph_poses,
                (wheel, self.visual_step),
                self.revisits[before:],
                mapper.render_factor,
                uncertain,
                tracks=tracks if "landmark-graph" in self.experiments else None,
                validate=validate,
                loop_validator=loop_validator,
            )
            stats["revisits"] = revisits
            if deltas is not None:
                stats.update(
                    apply_correction(self, mapper, tracker, deltas, self.graph.accepted_loops)
                )
            if (
                tracks is not None
                and "triangulated-depth" in self.experiments
                and not stats.get("isam_rejected_step")
            ):
                from deformation import deform_keyframe
                from depth_refine import track_scale

                poses = self.graph_poses[-3:]
                if deltas is not None:
                    poses = deltas[-3:] @ poses
                scale, count = track_scale(*tracks, poses, depth.shape)
                stats.update(
                    triangulated_tracks=count, triangulated_keyframes=int(scale is not None)
                )
                if scale is not None:
                    stats["deformed_gaussians"] = deform_keyframe(mapper, self, scale)
            return stats
        if deltas is None:
            return dict(revisits=revisits)
        move_map(mapper.model, mapper.owner, deltas)
        self.move_cameras(deltas, tracker, mapper.adjustment)
        if "overlap" in self.experiments:
            matched = {id(self.views[edge[0]]) for edge in self.revisits[before:]}
            mapper.replay_targets = [pair for pair in mapper.history if id(pair[0]) in matched]
            mapper.replay_until = mapper.step + 10
        return dict(revisits=revisits, corrections=deltas.tolist())

    def _tracks(self):
        """Join adjacent XFeat matches by exact middle keypoint, never by proximity."""
        if self.previous_pair is None:
            return None
        a, b = self.previous_pair
        c, d = self.adjacent
        middle, left, right = np.intersect1d(b, c, return_indices=True)
        if len(middle) < 12:
            return None
        views = self.features[-3:]
        rows = a[left], middle, d[right]
        xyz = np.stack([view["points"][ids] for view, ids in zip(views, rows)])
        return xyz, np.asarray([view["intrinsics"] for view in views])

    def observe(self, view, rgb, depth, intrinsics, window, measurements=None, *, mapper=None):
        """Add a keyframe. Return one world correction per keyframe, or None, and the revisits."""
        features = self.matcher.extract(rgb)
        pixels = features["keypoints"].double().cpu().numpy()
        x, y = features["keypoints"].round().long().cpu().numpy().T
        z = depth[y, x]
        fx, fy, cx, cy = intrinsics
        features["points"] = np.column_stack(((pixels - [cx, cy]) / [fx, fy] * z[:, None], z))
        features["valid"] = np.isfinite(z) & (z > self.near_plane)
        features["intrinsics"] = tuple(intrinsics)
        self.views.append(view)
        self.features.append(features)
        k = len(self.views) - 1
        poses = np.array([self.pose(i) for i in range(k + 1)])
        if self.graph is not None:
            self.graph_poses = poses
            # Match keyframes directly instead of recomposing partially fused
            # per-frame priors and counting the wheel observation twice.
            self.visual_step = None
            self.previous_pair, self.adjacent = self.adjacent, None
            if k:
                step = self.match(k - 1, features, pixels, intrinsics, rgb.shape)
                if step is not None and np.min(self.weight) >= 0.55:
                    self.visual_step = step
        elif k and measurements is not None:
            # The tracked pose already used the wheels. Substitute the two
            # original measurements so adjustment cannot feed them back twice.
            self.odometry.extend(wheel_edges(k - 1, k, *measurements))
        elif k:
            self.steps.append([k - 1, k, None, 0.05 if self.uncertain else 1.0])
        self.uncertain = False
        # Local adjustment moved the last three keyframes since the previous call.
        for step in self.steps[-4:]:
            if step[1] > k - 4:
                step[2] = inverse(poses[step[0]]) @ poses[step[1]]

        revisits = []
        self.held_matches.clear()
        drifted = []
        staged = []
        # Recent views and the mapping window already constrain each other.
        active = {id(camera) for camera, _ in window}
        older = [i for i in range(k + 1 - len(window)) if id(self.views[i]) not in active]
        for old in self.similar(features, older):
            self.weight = 1.0
            measured = self.match(old, features, pixels, intrinsics, rgb.shape)
            if measured is None or (self.graph is not None and np.min(self.weight) < 0.55):
                continue
            current = inverse(poses[old]) @ poses[k]
            error = inverse(measured) @ current
            shift = float(np.linalg.norm(error[:3, 3]))
            turn = float(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
            revisits.append(dict(keyframe=old, shift_m=shift, turn_deg=turn))
            tolerance = max(MAX_SHIFT_M, MAX_SHIFT_RATIO * np.linalg.norm(measured[:3, 3]))
            agrees = shift < tolerance and turn < MAX_TURN_DEG
            drifted.append(not agrees)
            if not self.experiments or agrees:
                estimate = current if agrees and self.graph is None else measured
                self.revisits.append([old, k, estimate, self.weight])
            else:
                staged.append(([old, k, measured, self.weight], revisits[-1]))
            if "confidence" in self.experiments:
                revisits[-1]["weight"] = np.asarray(self.weight).tolist()
        # One disagreeing match can be a wrong match. Most of them have to agree on the drift.
        if not drifted or np.mean(drifted) <= 0.5:
            return None, revisits
        # Never let a rejected minority re-enter the next graph solve. Only
        # spend the registration budget on edges that passed the drift vote.
        for edge, log in staged:
            if "register" in self.experiments and mapper is not None:
                from loop_registration import register

                refined = register(mapper, self.views, poses, edge[0], edge[2], self.near_plane)
                log["registered"] = refined is not None
                if refined is not None:
                    edge[2] = refined
            self.revisits.append(edge)
        if self.graph is not None:
            return None, revisits
        edges = self.steps + self.odometry + self.revisits
        return optimize(poses, edges) @ inverse(poses), revisits

    def pose(self, k):
        matrix = np.eye(4)
        matrix[:3] = self.views[k].camera_to_worlds[0].double().cpu().numpy() * [1, -1, -1, 1]
        # The mapper stores float32 axes. Project them back onto rotations.
        matrix[:3, :3] = Rotation.from_matrix(matrix[:3, :3]).as_matrix()
        return matrix

    @torch.inference_mode()
    def similar(self, current, older):
        """Return the older keyframes that share most mutual nearest descriptors."""
        # A plain wall can have no features at all.
        older = [i for i in older if len(self.features[i]["descriptors"])]
        if not older or not len(current["descriptors"]):
            return []
        scores = []
        for i in older:
            table = self.features[i]["descriptors"] @ current["descriptors"].T
            score, forward = table.max(1)
            mutual = table.argmax(0)[forward] == torch.arange(len(forward), device=table.device)
            scores.append((mutual & (score > 0.82)).sum())
        best = torch.stack(scores).argsort(descending=True)[:CANDIDATES].tolist()
        return [older[i] for i in best]

    def match(self, old, features, pixels, intrinsics, shape):
        """Measure old_from_current with PnP on the depth of the old keyframe."""
        index = old
        old = self.features[old]
        first, second = self.matcher.match(old, features, shape)
        # Never reduce the matches used for adjacent-keyframe odometry.
        if self.experiments & {"validate-xfeat", "validate-fusion"} and index < len(self.views) - 2:
            from xfeat_validation import split_matches

            train, held = split_matches(
                first, second, old["valid"], features["valid"], pixels, shape, MIN_INLIERS
            )
            if len(held):
                a, b = first[held], second[held]
                self.held_matches[index] = (
                    old["points"][a],
                    old["keypoints"].double().cpu().numpy()[a],
                    old["intrinsics"],
                    features["points"][b],
                    pixels[b],
                    intrinsics,
                )
                first, second = first[train], second[train]
        keep = old["valid"][first]
        if keep.sum() < MIN_INLIERS:
            return None
        delta, _ = solve_motion(
            old["points"][first[keep]],
            pixels[second[keep]],
            intrinsics,
            fewest=MIN_INLIERS,
            ratio=0.1,
            trials=300,
        )
        if delta is not None and "confidence" in self.experiments:
            good = features["valid"][second]
            reverse = None
            if good.sum() >= MIN_INLIERS:
                reverse, _ = solve_motion(
                    features["points"][second[good]],
                    old["keypoints"].double().cpu().numpy()[first[good]],
                    old["intrinsics"],
                    fewest=MIN_INLIERS,
                    ratio=0.1,
                    trials=300,
                )
            self.weight = cycle_weight(delta, reverse)
        if (
            index == len(self.views) - 2
            and delta is not None
            and self.experiments & {"triangulated-depth", "landmark-graph"}
            and np.min(self.weight) >= 0.55
        ):
            valid = old["valid"][first] & features["valid"][second]
            self.adjacent = first[valid], second[valid]
        return delta

    @torch.no_grad()
    def move_cameras(self, deltas, tracker, adjustment):
        """Correct every camera that the next frame will read."""
        deltas = tracker.pose.new_tensor(deltas)
        axes = tracker.pose.new_tensor([1, -1, -1, 1])
        for view, delta in zip(self.views, deltas):
            pose = torch.eye(4, dtype=delta.dtype, device=delta.device)
            pose[:3] = view.camera_to_worlds[0] * axes
            view.camera_to_worlds[0].copy_((delta @ pose)[:3] * axes)
        for local in adjustment.poses.values() if adjustment else ():
            local.pose[:3].copy_(local.view.camera_to_worlds[0] * axes)
        tracker.pose = deltas[-1] @ tracker.pose
        if tracker.previous is not None:
            tracker.previous = deltas[-1] @ tracker.previous


@torch.no_grad()
def move_map(model, owner, deltas):
    """Move every Gaussian rigidly with the keyframe that created it."""
    matrices = torch.as_tensor(deltas, dtype=model.means.dtype, device=model.means.device)
    own = matrices[owner]
    model.means.copy_(torch.einsum("nij,nj->ni", own[:, :3, :3], model.means) + own[:, :3, 3])
    modes = os.getenv("SPLAT_EXPERIMENTS", "").split(",")
    if {"selective-sh", "quadratic-sh", "adaptive-sh"}.intersection(modes) and hasattr(
        model, "features_rest"
    ):
        # Rotate first-order coefficients in gsplat's (-y, z, -x) basis.
        basis = matrices.new_tensor([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
        rotations = basis @ matrices[:, :3, :3] @ basis.T
        sh = model.features_rest[:, :3]
        sh.copy_(torch.bmm(rotations[owner], sh))
        if "quadratic-sh" in modes or "adaptive-sh" in modes:
            from gaussian_splatting_slam.sh2 import rotate2_

            rotate2_(model.features_rest[:, 3:8], matrices[:, :3, :3], owner)
        if "adaptive-sh" in modes:
            from gaussian_splatting_slam.sh3 import rotate3_

            rotate3_(model.features_rest[:, 8:15], matrices[:, :3, :3], owner)
    turns = Rotation.from_matrix(deltas[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    w, v = torch.as_tensor(turns).to(matrices)[owner].split((1, 3), dim=1)
    qw, qv = model.quats.split((1, 3), dim=1)
    model.quats.copy_(
        torch.cat(
            (w * qw - (v * qv).sum(1, keepdim=True), w * qv + qw * v + torch.cross(v, qv, dim=1)),
            dim=1,
        )
    )
