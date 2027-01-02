"""Camera conventions and causal tracking against the last completed Gaussian map."""

import math
import os
from collections import deque

import torch
import torch.nn.functional as F
from nerfstudio.cameras.cameras import Cameras
from scipy.spatial.transform import Rotation

from gaussian_splatting_slam.raster_tracking import FrozenMap, track, track_keyframe_rgbd

# Pull of the pose refinement towards the motion measured with wheels.
WHEEL_WEIGHT = 100.0


def make_view(pose, intrinsics, batch):
    ns_pose = pose[:3] * pose.new_tensor([1, -1, -1, 1])
    h, w = batch["image"].shape[:2]
    fx, fy, cx, cy = intrinsics
    return Cameras(
        camera_to_worlds=ns_pose[None].cpu(),
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=w,
        height=h,
        metadata={"cam_idx": 0},
    ).to(pose.device)


def predict_motion(history, stamp):
    """Extrapolate average translation and rotation from accepted raster poses."""
    first_time, first = history[0]
    last_time, last = history[-1]
    # Limit extrapolation to two typical frame intervals after a gap.
    fraction = 0.8 * min((stamp - last_time) / (last_time - first_time), 2 / (len(history) - 1))
    relative = last[:3, :3] @ first[:3, :3].T
    rotvec = Rotation.from_matrix(relative.cpu().double().numpy()).as_rotvec()
    increment = Rotation.from_rotvec(fraction * rotvec).as_matrix()
    initial = last.clone()
    initial[:3, :3] = last.new_tensor(increment) @ last[:3, :3]
    initial[:3, 3] += fraction * (last[:3, 3] - first[:3, 3])
    return initial


@torch.no_grad()
def raster_seed(model, pose, previous, interval, intrinsics, batch, near_plane):
    """Search coarse RGB-D renders for a starting pose after a long frame interval."""
    image = batch["image"]
    scene = FrozenMap(
        model,
        pose,
        intrinsics,
        *image.shape[:2],
        downsample=4,
        near_plane=near_plane,
        stable_projection=True,
    )
    rgb = F.avg_pool2d(image.float().permute(2, 0, 1), 4).permute(1, 2, 0) / 255
    depth = batch["depth_image"][2::4, 2::4, 0]
    valid = (depth > 0) & torch.isfinite(depth)
    # Scale the search by the predicted axial depth in metres. Bound the
    # influence of distant backgrounds and fall back safely on empty crops.
    samples = depth[valid]
    if not samples.numel():
        return pose
    depth_scale = samples.median().clamp(0.6, 3.0)
    basis = pose[:3, :3]
    delta = pose.new_zeros(6)
    if previous is not None:
        last_pose, dt = previous
        scale = 0.9 * min(interval / dt, 2.0)
        delta[3:] = (last_pose[:3, 3] - pose[:3, 3]) * scale
        rotation = last_pose[:3, :3] @ basis.T
        delta[:3] = 0.5 * scale * (rotation - rotation.T)[[2, 0, 1], [1, 2, 0]]

    def best(candidates):
        losses = []
        for candidate in candidates.unbind():
            color, z, alpha = scene.render(candidate)
            mask = (alpha > 0.6) & valid
            overlap = mask.float().mean()
            photo = (color - rgb).abs().mean(dim=-1).clamp(max=0.4)
            geom = ((z - depth).abs() / depth.clamp_min(0.2)).clamp(max=0.5)
            match = torch.where(mask, photo + 0.35 * geom, 0.0).mean()
            # Penalize lost overlap without rewarding a shift into empty space.
            score = match / overlap.clamp_min(0.15) + 0.08 * (1 - overlap)
            losses.append(torch.where(overlap >= 0.15, score, torch.inf))
        return candidates[torch.stack(losses).argmin()]

    # Try both constant velocity and the stationary pose. Explore translations
    # in optical coordinates, then refine jointly with small orientation changes.
    delta = best(torch.stack([pose.new_zeros(6), delta]))
    axes = torch.cat((basis.T, -basis.T), dim=0)
    zero = torch.zeros_like(axes)
    for factor in (0.24, 0.12, 0.06, 0.03):
        translations = torch.cat([zero, axes * depth_scale * factor], dim=1)
        rotations = torch.cat([axes * (factor * 0.35), zero], dim=1)
        delta = best(torch.cat([delta[None], delta + translations, delta + rotations]))
    return scene.camera_pose(delta)


def pose_distance(first, second):
    """Distance in metres and angle in degrees between two poses."""
    cosine = ((first[:3, :3] * second[:3, :3]).sum().item() - 1) / 2
    turn = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return (first[:3, 3] - second[:3, 3]).norm().item(), turn


class MapTracker:
    def __init__(
        self,
        iterations,
        *,
        keyframe_mode=False,
        motion_prior=None,
        near_plane=0.01,
        stable_projection=False,
        exposure=False,
        rgbd_preset=False,
        hold_pnp=False,
        wheels=None,
        accelerometer=None,
        wheel_tilt=None,
    ):
        if (exposure or rgbd_preset) and not keyframe_mode:
            raise ValueError("Camera adjustments require a keyframe profile")
        self.exposure = exposure
        self.rgbd_preset = rgbd_preset
        self.keyframe_mode = keyframe_mode
        self.near_plane = near_plane
        self.stable_projection = stable_projection
        priors = (None, "last", "smooth", "regularized", "raster", "orb-pnp", "orb-xfeat")
        if motion_prior not in priors:
            raise ValueError("Unknown motion prior")
        if motion_prior and not keyframe_mode:
            raise ValueError("The original tracker has a built-in motion prior")
        self.motion_prior = motion_prior if keyframe_mode else "last"
        self.orb = None
        experiments = set(os.getenv("SPLAT_EXPERIMENTS", "").split(",")) if rgbd_preset else set()
        sensor = os.getenv("SPLATSLAM_DEPTH_TOPIC") or os.getenv("DEPTH_BACKEND") == "sensor"
        self.refine = bool(experiments & {"multiview", "spatial"}) and not sensor
        self.spatial = "spatial" in experiments
        self.deform = "deform" in experiments
        self.refined_depth = self.previous_depth_scale = None
        self.landmarks = None
        self.previous_is_keyframe = False
        self.frame = -1
        if experiments & {"landmarks", "jointdepth"}:
            from landmarks import LandmarkTracks

            self.landmarks = LandmarkTracks(joint_depth="jointdepth" in experiments and not sensor)
        self.pnp_guard = "pnp-guard" in experiments
        joint = getattr(wheels, "mode", None) == "joint"
        retain = self.refine or self.landmarks is not None or self.pnp_guard or joint
        if motion_prior == "orb-pnp":
            from orb_pnp import OrbPnP

            self.orb = OrbPnP(near_plane, retain_matches=retain)
        elif motion_prior == "orb-xfeat":
            from orb_pnp import OrbXFeat

            self.orb = OrbXFeat(near_plane, retain_matches=retain)
        self.hold_pnp = hold_pnp
        if wheels is not None and self.orb is None:
            raise ValueError("Wheel odometry requires an ORB motion prior")
        self.wheels = wheels
        self.wheel_tilt = wheel_tilt
        self.joint = None
        if joint:
            from joint_graph import JointGraph

            self.joint = JointGraph(
                wheels,
                self.orb.matcher,
                near_plane,
                accelerometer=accelerometer,
                wheel_tilt=wheel_tilt,
            )
        self.motion_weight = 10.0 if motion_prior == "regularized" else 0.0
        self.history = deque(maxlen=6)
        self.iterations = iterations
        self.pose = None
        self.previous = None
        self.previous_interval = None
        self.stamp = float("-inf")

    def update(self, model, stamp, intrinsics, batch, *, rgbd=None):
        self.refined_depth = self.previous_depth_scale = None
        if stamp <= self.stamp:
            raise ValueError("RGB timestamps must increase")
        delta, inliers = None, 0
        source = None
        prior = None
        pnp_used = False
        if self.orb is not None:
            # Reuse the incoming CPU packet to avoid reading images back from CUDA.
            if rgbd is None:
                rgbd = batch["image"].cpu().numpy(), batch["depth_image"][..., 0].cpu().numpy()
            delta, inliers = self.orb.update(*rgbd, intrinsics)
            pnp_used = delta is not None
            if self.joint is not None:
                previous = self.pose.detach().cpu().numpy() if self.pose is not None else None
                prior, source, support = self.joint.update(
                    stamp, *rgbd, intrinsics, previous, delta, inliers
                )
                # The graph measures raw depth. Raster tracking, mapping and the next
                # frame's forward PnP must all see the same corrected depths.
                self.refined_depth = rgbd[1] * self.joint.scale
                self.orb.replace_depth(self.refined_depth)
                batch["depth_image"] = batch["depth_image"] * self.joint.scale
                if prior is not None:
                    pnp_used, inliers = support > 0, support
            elif self.wheels is not None:
                delta = self.wheels.update(stamp, delta, inliers=inliers)
                source = self.wheels.source
                pnp_used = pnp_used and source != "wheels"
        wide_gap = self.pose is not None and stamp - self.stamp >= 1 / 15
        allow_search = self.motion_prior in ("raster", "orb-pnp", "orb-xfeat")
        if allow_search:
            batch["early_keyframe"] = wide_gap
        if self.pose is None:
            pose = torch.eye(4, device=batch["image"].device)
            stats = {"exposure": [0.0, 0.0]} if self.exposure else {}
        else:
            initial = self.pose
            if prior is not None:
                initial = self.pose.new_tensor(prior)
            elif self.motion_prior in ("smooth", "regularized") and len(self.history) >= 2:
                initial = predict_motion(self.history, stamp)
            elif delta is not None:
                initial = self.pose @ self.pose.new_tensor(delta)
            elif allow_search and wide_gap:
                initial = raster_seed(
                    model,
                    self.pose,
                    (self.previous, self.previous_interval) if self.previous is not None else None,
                    stamp - self.stamp,
                    intrinsics,
                    batch,
                    self.near_plane,
                )
            elif self.motion_prior == "last" and self.previous is not None:
                # Dampen the motion guess and re-orthogonalize to avoid accumulated
                # scale/shear over long replays. Only raster residuals refine this guess.
                # Compose T_now @ inverse(T_prev) @ T_now using the rigid
                # inverse. A general 4x4 inverse drifts in the homogeneous row.
                relative = self.pose[:3, :3] @ self.previous[:3, :3].T
                initial = self.pose.clone()
                initial[:3, :3] = torch.lerp(self.pose[:3, :3], relative @ self.pose[:3, :3], 0.8)
                initial[:3, 3] += 0.8 * (relative @ (self.pose[:3, 3] - self.previous[:3, 3]))
                x = F.normalize(initial[:3, 0], dim=0)
                z = F.normalize(torch.cross(x, initial[:3, 1], dim=0), dim=0)
                initial[:3, :3] = torch.stack((x, torch.cross(z, x, dim=0), z), dim=1)
            if self.keyframe_mode:
                weight = self.motion_weight if len(self.history) >= 2 else 0.0
                guarded = self.pnp_guard and pnp_used and self.wheels is None
                if source in ("points", "wheels"):
                    # Depth and wheels can differ in scale. Refine close to the measured motion.
                    weight = WHEEL_WEIGHT
                elif guarded:
                    from landmarks import pnp_weight

                    weight = pnp_weight(
                        self.orb.matches, delta, rgbd[1], intrinsics, stamp - self.stamp
                    )
                try:
                    pose, stats = track_keyframe_rgbd(
                        model,
                        initial,
                        intrinsics,
                        batch,
                        self.iterations,
                        motion_weight=weight,
                        near_plane=self.near_plane,
                        stable_projection=self.stable_projection,
                        exposure=self.exposure,
                        rgbd_preset=self.rgbd_preset,
                    )
                except RuntimeError as error:
                    # A fast turn can point at surfaces the map does not cover yet.
                    # A measured wheel step can bridge a complete loss of matches.
                    supported = source == "wheels" or (pnp_used and inliers >= 40)
                    if (
                        (delta is None and prior is None)
                        or not supported
                        or "coverage" not in str(error)
                    ):
                        raise
                    pose, stats = initial, dict(tracking_skipped=True)
                if guarded and not stats.get("tracking_skipped"):
                    stats["pnp_weight"] = weight
            else:
                pose, stats = track(model, initial, intrinsics, batch, self.iterations)
            if self.hold_pnp and pnp_used and inliers >= 100:
                # Where the map covers little of the view it can pull the camera away.
                # Many matched points locate the camera better than that.
                shift, turn = pose_distance(pose, initial)
                if shift > 0.05 or turn > 3:
                    pose = initial
                    stats["tracking_rejected"] = True
            if stats.get("tracking_skipped") or stats.get("tracking_rejected"):
                # No refinement at this pose means no rendered depth or exposure either.
                depth = batch["depth_image"]
                valid = torch.isfinite(depth) & (depth > 0)
                stats["rendered_median_m"] = depth[valid].median().item()
                if self.exposure:
                    stats["exposure"] = [0.0, 0.0]
            if self.orb is not None:
                stats.update(pnp_used=pnp_used, pnp_inliers=inliers)
                if self.wheels is not None:
                    stats["motion_source"] = source
                if self.motion_prior == "orb-xfeat":
                    stats["xfeat_used"] = self.orb.used_xfeat
        if self.joint is not None:
            stats.update(wheel_depth_scale=self.joint.scale, joint_inliers=support)
            if self.joint.accelerometer is not None:
                stats.update(self.joint.gravity_stats())
            if self.wheel_tilt:
                stats.update(self.joint.tilt_stats())
        if self.refine or self.landmarks is not None:
            matches = None
            relative = None
            if (
                self.pose is not None
                and pnp_used
                and not (stats.get("tracking_skipped") or stats.get("tracking_rejected"))
            ):
                matches = self.orb.matches
                relative = torch.linalg.solve(self.pose, pose).detach().cpu().numpy()
                if self.refine:
                    from depth_refine import refine_depth

                    self.refined_depth, self.previous_depth_scale = refine_depth(
                        matches,
                        relative,
                        rgbd[1],
                        intrinsics,
                        spatial=self.spatial,
                        split=self.deform and self.previous_is_keyframe,
                    )
                    if self.refined_depth is not None:
                        self.orb.replace_depth(self.refined_depth)
                        batch["depth_image"] = torch.as_tensor(
                            self.refined_depth, device=pose.device
                        )[..., None]
            if self.refine:
                stats["depth_refined"] = self.refined_depth is not None
            if self.landmarks is not None:
                depth = self.refined_depth if self.refined_depth is not None else rgbd[1]
                links = self.landmarks.update(
                    matches,
                    relative,
                    depth,
                    intrinsics,
                    self.frame if self.previous_is_keyframe else None,
                    self.previous_depth_scale,
                )
                stats["landmark_count"] = 0 if links is None else len(links[1])
                if links is not None:
                    batch["landmarks"] = links
        if self.motion_prior in ("smooth", "regularized"):
            self.history.append((stamp, pose))
        if self.pose is not None:
            self.previous_interval = stamp - self.stamp
        self.previous, self.pose, self.stamp = self.pose, pose, stamp
        self.frame += 1
        return make_view(pose, intrinsics, batch), stats
