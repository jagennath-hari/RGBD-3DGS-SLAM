"""Validate mapper profiles and resolve budgets before initializing CUDA."""

import argparse
import math
import os

GRAPH_VALIDATORS = {"validate-graph", "validate-loops", "validate-xfeat", "validate-fusion"}


def planar(text):
    """Parse X,Y in metres."""
    x, y = map(float, text.split(","))
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Expected finite metres")
    return x, y


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--semantics", action="store_true")
    parser.add_argument(
        "--profile",
        choices=[
            "splatslam",
            "splatslam-keyframes",
            "splatslam-window",
            "splatslam-rgbd",
        ],
        default="splatslam",
    )
    parser.add_argument("--exposure", action="store_true")
    parser.add_argument("--local-ba", action="store_true")
    parser.add_argument("--adaptive-seeds", action="store_true")
    parser.add_argument("--densify", action="store_true")
    parser.add_argument("--raster-overlap", action="store_true")
    parser.add_argument("--scheduled-pruning", action="store_true")
    parser.add_argument("--stable-projection", action="store_true")
    parser.add_argument("--near-plane", type=float, choices=(0.01, 0.2), default=0.01)
    parser.add_argument(
        "--motion-prior",
        choices=["none", "last", "smooth", "regularized", "raster", "orb-pnp", "orb-xfeat"],
    )
    parser.add_argument("--revisit", action="store_true")
    parser.add_argument("--splat-graph", action="store_true", help="Use RGB-D iSAM2 with revisits")
    parser.add_argument("--wheels", help="Rows of timestamp_s x_m y_m yaw_rad")
    parser.add_argument("--accelerometer", help="TUM timestamp_s ax ay az for joint wheel fusion")
    parser.add_argument("--wheel-tilt", choices=("auto",), help="Estimate camera tilt from turns")
    parser.add_argument(
        "--wheel-fusion",
        choices=("graph", "joint", "filter", "scale"),
        help="Use joint for GTSAM pose and depth-scale optimization (implies --wheel-depth)",
    )
    parser.add_argument("--wheel-depth", action="store_true", help="Scale predicted depth")
    parser.add_argument("--wheel-offset", type=planar, default=(0.0, 0.0))
    parser.add_argument("--seed-spacing", type=int, default=8)
    parser.add_argument("--rotation-keyframes", action="store_true")
    parser.add_argument("--keyframe-steps", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--tracking-steps", type=int)
    parser.add_argument("--mapping-steps", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args(argv)
    seed = os.getenv("SPLAT_SEED", "42")
    if not seed.isdecimal() or len(seed) > 10 or int(seed) >= 2**32:
        parser.error("SPLAT_SEED must be an integer from 0 to 4294967295")
    args.seed = int(seed)
    if not args.wheels and (args.wheel_fusion or args.wheel_offset != (0.0, 0.0)):
        parser.error("Wheel fusion and camera offset require --wheels")
    if args.wheels and not args.wheel_fusion:
        args.wheel_fusion = "graph"
    if args.accelerometer is not None and (not args.accelerometer or args.wheel_fusion != "joint"):
        parser.error("--accelerometer requires a file and --wheel-fusion joint")
    if args.wheel_tilt and args.wheel_fusion != "joint":
        parser.error("--wheel-tilt requires --wheel-fusion joint")
    if args.splat_graph and args.wheels and args.wheel_fusion != "joint":
        parser.error("Use --wheel-fusion joint with --splat-graph and wheels")
    args.splat_graph |= args.revisit and args.wheel_fusion == "joint"
    args.revisit |= args.splat_graph
    args.joint_window = args.profile in ("splatslam-window", "splatslam-rgbd")
    args.rgbd_preset = args.profile == "splatslam-rgbd"
    experiments = set(os.environ.get("SPLAT_EXPERIMENTS", "").split(",")) - {""}
    refinement = {"spatial", "multiview"}
    triangulation = {"triangulated-depth", "landmark-graph"}
    loop = {"register", "confidence", "overlap", "deform"}
    regions = {"region-tracks", "footprint-ids", "region-confidence"}
    unknown = (
        experiments
        - refinement
        - triangulation
        - loop
        - regions
        - GRAPH_VALIDATORS
        - {
            "coverage",
            "prune",
            "surface",
            "tiles",
            "subtiles",
            "stable",
            "normalized",
            "fused",
            "fused-adam",
            "viewcolor",
            "inverse-seeds",
            "color-refine",
            "color-ls",
            "selective-sh",
            "quadratic-sh",
            "brush-split",
            "detail-budget",
            "persistent-stats",
            "reserve-growth",
            "protect-children",
            "frequency-split",
            "contrast-children",
            "adaptive-sh",
            "spatial-texture",
            "tangent-split",
            "surface-retention",
            "geometry-lock",
            "ray-distortion",
            "absgrad",
            "ssim-loss",
            "residual-seeds",
            "structure-split",
            "mip-floor",
            "adaptive-views",
            "ray",
            "normal",
            "uncertain",
            "landmarks",
            "pnp-guard",
            "jointdepth",
            "transmit",
            "dual",
        }
    )
    if unknown:
        parser.error(f"Unknown reconstruction experiments: {sorted(unknown)}")
    if experiments and not args.rgbd_preset:
        parser.error("Reconstruction experiments require splatslam-rgbd")
    if {"brush-split", "structure-split"} <= experiments:
        parser.error("Select one Gaussian split policy")
    if {"normal", "ray-distortion"} <= experiments:
        parser.error("Select one ray depth regularizer")
    harmonics = {"selective-sh", "quadratic-sh", "adaptive-sh"}
    fitting = harmonics | {"color-ls"}
    detail = {"frequency-split", "contrast-children", "spatial-texture"}
    if len(harmonics & experiments) > 1:
        parser.error("Select one spherical harmonic order")
    if experiments & (fitting | detail | {"residual-seeds"}) and experiments & {"ray", "dual"}:
        parser.error("Color fitting and detail estimation require the standard RGB-D projection")
    if experiments & fitting and "color-refine" in experiments:
        parser.error("Choose either color-refine or least-squares color fitting")
    validation = experiments & GRAPH_VALIDATORS
    if len(validation) > 1:
        parser.error("Select only one graph validation method")
    if validation and not args.splat_graph:
        parser.error("Graph validation requires --splat-graph")
    if experiments & regions and not args.semantics:
        parser.error("Region experiments require --semantics")
    if args.motion_prior is None and args.rgbd_preset:
        args.motion_prior = "orb-xfeat"
    elif args.motion_prior == "none":
        args.motion_prior = None
    if {"uncertain", "fused"} <= experiments:
        parser.error("Use normalized with uncertain. The fused loss uses uniform weights.")
    if experiments & {"landmarks", "jointdepth", "pnp-guard"} and args.motion_prior not in (
        "orb-pnp",
        "orb-xfeat",
    ):
        parser.error("Feature tracks require an ORB motion prior")
    if experiments & loop and not args.revisit:
        parser.error("Loop experiments and Gaussian deformation require --revisit")
    if "deform" in experiments and not experiments & refinement:
        parser.error("Gaussian deformation requires multiview or spatial depth refinement")
    sensor_depth = (
        bool(os.getenv("SPLATSLAM_DEPTH_TOPIC")) or os.getenv("DEPTH_BACKEND") == "sensor"
    )
    depth_refinement = experiments & (refinement | {"jointdepth"})
    if experiments & triangulation:
        if not args.splat_graph or sensor_depth:
            parser.error("Triangulation requires --splat-graph and predicted depth")
        if depth_refinement or "deform" in experiments:
            parser.error("Triangulation cannot use a second depth correction")
    if args.wheel_fusion == "joint":
        if not args.rgbd_preset or args.motion_prior != "orb-xfeat" or sensor_depth:
            parser.error(
                "Joint wheel fusion requires splatslam-rgbd, orb-xfeat and predicted depth"
            )
        if depth_refinement:
            parser.error("Joint wheel fusion cannot combine with depth refinement")
        args.wheel_depth = True
    if depth_refinement:
        if args.motion_prior not in ("orb-pnp", "orb-xfeat"):
            parser.error("Depth refinement requires an ORB motion prior")
        if sensor_depth:
            parser.error("Depth refinement requires predicted depth")
    if args.semantics and not args.rgbd_preset:
        parser.error("Semantic regions require splatslam-rgbd")
    if (args.exposure or args.local_ba) and not args.joint_window:
        parser.error("Camera adjustment requires the joint keyframe window")
    if args.rgbd_preset and not all(
        (
            args.exposure,
            args.local_ba,
            args.adaptive_seeds,
            args.densify,
            args.raster_overlap,
            args.scheduled_pruning,
            args.near_plane == 0.2,
            args.stable_projection,
        )
    ):
        parser.error("Incomplete splatslam-rgbd preset")
    if args.revisit and not (args.rgbd_preset and args.motion_prior == "orb-xfeat"):
        parser.error("Revisits require splatslam-rgbd with the orb-xfeat motion prior")
    if args.wheel_depth and not (args.wheels and args.motion_prior == "orb-xfeat"):
        parser.error("--wheel-depth requires --wheels and --motion-prior orb-xfeat")
    if args.wheel_depth and sensor_depth:
        parser.error("--wheel-depth requires predicted depth")
    if args.wheels and args.motion_prior not in ("orb-pnp", "orb-xfeat"):
        parser.error("Wheel odometry requires orb-pnp or orb-xfeat")
    if args.profile == "splatslam" and (
        args.stable_projection
        or args.near_plane != 0.01
        or args.adaptive_seeds
        or args.densify
        or args.raster_overlap
        or args.scheduled_pruning
    ):
        parser.error("Refinements require a keyframe profile")
    if args.keyframe_steps is None:
        args.keyframe_steps = 10 if args.joint_window else 150
    if args.tracking_steps is None:
        if args.motion_prior in ("orb-pnp", "orb-xfeat"):
            args.tracking_steps = 60
        else:
            args.tracking_steps = 100 if args.profile != "splatslam" else 12
    if args.mapping_steps is None:
        args.mapping_steps = 1 if args.profile != "splatslam" else 4
    if min(args.tracking_steps, args.mapping_steps) < 1:
        parser.error("Tracking and mapping budgets must be positive")
    if args.profile != "splatslam" and (
        args.steps is not None
        or args.keyframe_steps < args.mapping_steps
        or os.environ.get("FIXED_CAMERA") != "1"
    ):
        parser.error("Keyframe mapping requires fixed intrinsics and a valid keyframe budget")
    if args.steps is not None and (not args.frames or args.steps < args.frames):
        parser.error("Each mapping frame requires at least one update")
    return args
