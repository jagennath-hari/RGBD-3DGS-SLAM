"""Consume RGB-D observations and verify the reloaded map on the final frame."""

import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from options import GRAPH_VALIDATORS, parse_args
from scene import MapTracker
from stream import FOUNDATIONGEO, ReplayInterrupted, read_frame, valid_count
from wheels import WheelDepth, WheelOdometry


def evaluate_depth(outputs, batch, run):
    target = batch["depth_image"].to(outputs["depth"])
    prediction = outputs["depth"]
    observed = torch.isfinite(target) & (target > 0)
    covered = (outputs["accumulation"] >= 0.5) & torch.isfinite(prediction) & (prediction > 0)
    valid = observed & covered
    if valid.shape != target.shape or not valid.any():
        raise RuntimeError("No valid registered depth pixels for evaluation")
    residual = prediction[valid] - target[valid]
    # Store raw metres separately from the shared-scale visualization.
    rendered = torch.where(covered, prediction, 0)
    np.save(run / "last-frame-depth-m.npy", rendered[..., 0].cpu().numpy(), allow_pickle=False)
    pair = torch.cat((torch.where(observed, target, 0), rendered), dim=1)
    Image.fromarray((pair[..., 0].clamp(0, 5) * 51).byte().cpu().numpy()).save(
        run / "last-frame-depth.png"
    )
    source = os.environ.get("DEPTH_BACKEND", "foundationgeo-trt")
    if os.environ.get("SPLATSLAM_DEPTH_TOPIC"):
        source = "sensor"
    return {
        f"{source}_agreement_rmse_m": residual.square().mean().sqrt().item(),
        f"{source}_agreement_mae_m": residual.abs().mean().item(),
        "depth_coverage": (valid.sum() / observed.sum()).item(),
        "depth_pixels": valid.sum().item(),
    }


def save_map(mapper, entry, run, pose):
    # Publish each completed update atomically so a reader never sees a partial map.
    temporary = run / "map.tmp"
    state = mapper.model.state_dict()
    geometry = state.pop("geometry_logits", None)
    torch.save(
        {
            "model": state,
            **({"geometry_logits": geometry} if geometry is not None else {}),
            **({"regions": mapper.region_state()} if hasattr(mapper, "regions") else {}),
            "step": mapper.step,
            "intrinsics": entry["intrinsics"],
            "timestamp": entry["timestamp"],
            "world_from_cv": pose,
        },
        temporary,
    )
    temporary.replace(run / "map.pt")


@torch.no_grad()
def evaluate(mapper, camera, batch, run):
    state = torch.load(run / "map.pt", map_location="cpu", weights_only=True)
    model = mapper.model
    if "geometry_logits" in state:
        state["model"]["geometry_logits"] = state["geometry_logits"]
    model.load_state_dict(state["model"])
    model.step_cb(state["step"] - 1)
    outputs = model.eval()(camera)
    metrics, images = model.get_image_metrics_and_images(outputs, batch)
    metrics.update(evaluate_depth(outputs, batch, run))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Invalid next-view metrics: {metrics}")
    comparison = images["img"].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(comparison).save(run / "last-frame.png")
    return metrics


def mapping_progress(processed, total, gaussians, start):
    fps = processed / (time.perf_counter() - start)
    print(
        f"Mapping {processed}/{total} RGB frames ({processed / total:.1%}) | "
        f"{gaussians:,} Gaussians | {fps:.2f} FPS",
        flush=True,
    )


def train(args, run, report, output):
    experiments = os.getenv("SPLAT_EXPERIMENTS", "")
    if experiments:
        report["experiments"] = sorted(set(experiments.split(",")) - {""})
        report["experiment_counts"] = Counter()
        validate = bool(GRAPH_VALIDATORS.intersection(report["experiments"]))
        if validate:
            report["experiment_counts"].update(graph_checks=0, graph_vetoes=0)
    backend = os.environ.get("DEPTH_BACKEND", "foundationgeo-trt")
    depth_name = FOUNDATIONGEO.name
    peak_key = f"{backend}_peak_allocated_mib"
    from gaussian_splatting_slam.online import OnlineMapper

    mapper_class = OnlineMapper
    if args.semantics:
        from semantics.region_mapper import RegionMapper

        mapper_class = RegionMapper
    region_times = []
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    keyframe_mode = args.profile != "splatslam"
    extra = args.keyframe_steps - args.mapping_steps if keyframe_mode else 0
    if args.revisit:
        from places import OwnedMapper, PlaceMemory

        if args.semantics:
            # Both cooperative _resize implementations follow the same survivor/parent rows.
            class OwnedRegionMapper(RegionMapper, OwnedMapper):
                pass

            mapper_class = OwnedRegionMapper
        else:
            mapper_class = OwnedMapper
    mapper = mapper_class(
        keyframe_mode=keyframe_mode,
        max_points=120000 if "detail-budget" in report.get("experiments", ()) else 60000,
        keyframe_steps=extra,
        joint_window=args.joint_window,
        seed_spacing=args.seed_spacing,
        rotation_keyframes=args.rotation_keyframes,
        near_plane=args.near_plane,
        adaptive_seeds=args.adaptive_seeds,
        densify=args.densify,
        raster_overlap=args.raster_overlap,
        scheduled_pruning=args.scheduled_pruning,
        exposure=args.exposure,
        local_ba=args.local_ba,
        rgbd_preset=args.rgbd_preset,
    )
    accelerometer = None
    if args.wheel_tilt:
        report["wheel_tilt"] = args.wheel_tilt
    if args.accelerometer:
        from accelerometer import Accelerometer

        accelerometer = Accelerometer(args.accelerometer)
        report["accelerometer"] = True
    tracker = MapTracker(
        args.tracking_steps,
        keyframe_mode=keyframe_mode,
        motion_prior=args.motion_prior,
        near_plane=args.near_plane,
        stable_projection=args.stable_projection,
        exposure=args.exposure,
        rgbd_preset=args.rgbd_preset,
        hold_pnp=args.revisit,
        accelerometer=accelerometer,
        wheel_tilt=args.wheel_tilt,
        wheels=WheelOdometry(args.wheels, args.wheel_offset, mode=args.wheel_fusion)
        if args.wheels
        else None,
    )
    wheel_depth = None
    if args.wheel_depth and args.wheel_fusion != "joint":
        wheel_depth = WheelDepth(tracker.wheels, tracker.orb.matcher, tracker.near_plane)
    places = (
        PlaceMemory(tracker.orb.matcher, tracker.near_plane, splat_graph=args.splat_graph)
        if args.revisit
        else None
    )
    init_steps = 1050 if keyframe_mode else 60 + args.mapping_steps
    if args.steps:
        init_steps = (args.steps + args.frames - 1) // args.frames
    if mapper.scheduled_pruning:
        report["pruning_policy"] = "rgbd" if args.rgbd_preset else "selective"
    report.update(
        seed=args.seed,
        profile=args.profile,
        tracking_near_m=tracker.near_plane,
        stable_projection=tracker.stable_projection,
        motion_prior=bool(tracker.motion_prior),
        motion_mode=tracker.motion_prior,
        motion_weight=tracker.motion_weight,
        revisit=args.revisit,
        splat_graph=args.splat_graph,
        wheel_odometry=bool(args.wheels),
        wheel_fusion=args.wheel_fusion if args.wheels else None,
        wheel_offset=args.wheel_offset if args.wheels else None,
        wheel_depth=args.wheel_depth,
        seed_spacing=mapper.seed_spacing,
        rotation_keyframes=mapper.rotation_keyframes,
        adaptive_seeds=mapper.adaptive_seeds,
        densify=mapper.densify,
        raster_overlap=mapper.raster_overlap,
        scheduled_pruning=mapper.scheduled_pruning,
        exposure_adjustment=args.exposure,
        bundle_adjustment=args.local_ba,
        pose_window=3 if args.local_ba else 0,
        init_steps=init_steps,
        keyframe_steps=args.keyframe_steps if keyframe_mode else None,
        tracking_steps=args.tracking_steps,
        mapping_steps=args.mapping_steps if not args.steps else None,
        start=args.start,
        stride=args.stride,
        depth_source=os.environ.get("SPLATSLAM_DEPTH_TOPIC")
        or (f"{depth_name} {FOUNDATIONGEO.encoder}"),
        depth_backend=backend,
        weights=FOUNDATIONGEO.revision if backend != "sensor" else None,
        intrinsics_source=os.environ.get("SPLATSLAM_INFO_TOPIC")
        or (os.environ.get("SPLATSLAM_INTRINSICS") and "Supplied fixed calibration")
        or (
            f"{depth_name} fixed from first up to 5 frames"
            if os.environ.get("FIXED_CAMERA") == "1"
            else f"{depth_name} per-frame"
        ),
        pose_source="3DGS RGB-D raster tracking",
        tracking_renderer="gsplat projection + SplatSLAM RGB-D CUDA",
        depth_loss_weight=mapper.config.pipeline.model.depth_loss_weight,
        window=mapper.window.maxlen,
        max_points=mapper.max_points,
    )
    if backend != "sensor":
        report["depth_token_budget"] = FOUNDATIONGEO.tokens
    if os.environ.get("SPLATSLAM_DEPTH_TOPIC"):
        report["depth_backend"] = "sensor"
        report["depth_scale"] = os.environ.get("SPLATSLAM_DEPTH_SCALE") or "from encoding"
    elif os.environ.get("SPLATSLAM_DEPTH_SCALE"):
        report["depth_scale"] = float(os.environ["SPLATSLAM_DEPTH_SCALE"])
    total_frames = 0
    if os.environ.get("SPLATSLAM_VALIDATION") == "1":
        total_frames = int(os.environ.get("SPLATSLAM_TOTAL_FRAMES", "0"))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    peak = 0
    i = 0
    timings = []
    if args.wheels:
        report["wheel_motion_sources"] = Counter()
    interrupted = False
    live_view = os.environ.get("SPLATSLAM_LIVE_MAP") == "1"
    preview = os.environ.get("SPLATSLAM_PREVIEW")
    display = None
    if args.splat_graph:
        report["graph_counts"] = Counter(
            keyframes=0, rendered=0, factors=0, loops=0, corrections=0, refinement_steps=0
        )
    if "viewcolor" in report.get("experiments", ()):
        from live_map import DisplayExposure

        display = DisplayExposure()
    preview_splats = os.environ.get("SPLATSLAM_PREVIEW_SPLATS") == "1"
    with (run / "trajectory.jsonl").open("w") as log:
        while True:
            before = time.perf_counter()
            try:
                packet = read_frame(sys.stdin.buffer, semantics=args.semantics)
            except ReplayInterrupted:
                interrupted = True
                break
            if packet is None:
                break
            stamp, rgb, depth, allocated, inference_used, intrinsics, inference_ms, *grids = packet
            received = time.perf_counter()
            if wheel_depth is not None:
                scale = float(wheel_depth.update(stamp, rgb, depth, intrinsics))
                depth = depth * scale
            batch = dict(
                image=torch.from_numpy(rgb).cuda(),
                depth_image=torch.from_numpy(depth).cuda()[..., None],
            )
            input_depth = batch["depth_image"]
            camera, stats = tracker.update(
                mapper.model, stamp, intrinsics, batch, rgbd=(rgb, depth)
            )
            if wheel_depth is not None:
                stats["wheel_depth_scale"] = scale
            if tracker.refined_depth is not None:
                depth = tracker.refined_depth
            if tracker.previous_depth_scale is not None:
                from deformation import deform_keyframe

                stats["deformed_gaussians"] = deform_keyframe(
                    mapper, places, tracker.previous_depth_scale
                )
            if args.wheels and i:
                report["wheel_motion_sources"][stats.get("motion_source") or "unavailable"] += 1
            pose = tracker.pose.tolist()
            tracked = time.perf_counter()
            if args.steps:
                iterations = args.steps // args.frames + int(i < args.steps % args.frames)
            else:
                iterations = args.mapping_steps if i else report["init_steps"]
            entry = dict(
                index=i, timestamp=stamp, world_from_cv=pose, intrinsics=intrinsics, **stats
            )
            if args.exposure or args.local_ba:
                batch["frame_index"] = i
            if args.exposure:
                batch["exposure"] = stats["exposure"]
            if args.rgbd_preset and i:
                batch["rendered_median_m"] = stats["rendered_median_m"]
            if args.splat_graph:
                mapper.render_input = (
                    None if stats.get("tracking_skipped") else (tracker.pose, intrinsics)
                )
            entry.update(mapper.update(camera, batch, iterations))
            tracker.previous_is_keyframe = entry.get("keyframe", False)
            if args.local_ba and entry["keyframe"]:
                # Keep the incoming estimate in the log. Propagate the refined
                # current camera to the next track, including motion history.
                axes = tracker.pose.new_tensor([1, -1, -1, 1])
                tracker.pose[:3].copy_(camera.camera_to_worlds[0] * axes)
            if args.semantics and entry["keyframe"]:
                begin_regions = time.perf_counter()
                mapper.observe_regions(
                    camera,
                    tracker.pose,
                    intrinsics,
                    batch["image"],
                    grids[0],
                    batch["depth_image"][..., 0],
                )
                region_ms = (time.perf_counter() - begin_regions) * 1000
            if display is not None:
                display.update(entry)
            if places:
                entry.update(places.update(mapper, tracker, camera, rgb, depth, entry))
            if args.splat_graph and entry["keyframe"]:
                report["graph_counts"].update(
                    keyframes=1,
                    rendered=int(entry["isam_render_rank"] > 0),
                    factors=entry["isam_factors"],
                    loops=entry["isam_loops"],
                    corrections=int("corrections" in entry),
                    refinement_steps=entry.get("graph_refinement_steps", 0),
                )
            if experiments:
                counts = report["experiment_counts"]
                if validate:
                    for check in entry.get("isam_validation", ()):
                        counts["graph_checks"] += 1
                        counts["graph_vetoes"] += int(not check["accepted"])
                if "pnp-guard" in report["experiments"]:
                    counts["guarded_frames"] += int(entry.get("pnp_weight", 0) > 0)
                if "color-refine" in report["experiments"]:
                    for key in ("color_refine_attempted", "color_refine_accepted"):
                        counts[key] += entry.get(key, 0)
                for key in (
                    "color_ls_attempted",
                    "color_ls_accepted",
                    "sh_updated",
                    "sh2_updated",
                    "sh3_updated",
                    "frequency_candidates",
                    "triangulated_tracks",
                    "triangulated_keyframes",
                    "isam_landmarks",
                    "tangent_pairs",
                    "geometry_damped",
                    "surfaces_preserved",
                    "contrast_pairs",
                    "texture_pairs",
                    "mip_adjusted",
                    "adaptive_pairs",
                ):
                    if key in entry:
                        counts[key] += entry[key]
                counts["refined_frames"] += int(entry.get("depth_refined", False))
                counts["deformed_rows"] += entry.get("deformed_gaussians", 0)
                counts["graph_updates"] += int("corrections" in entry)
                counts["overlap_steps"] += entry.get("overlap_steps", 0)
                for edge in entry.get("revisits", ()):
                    counts["registration_candidates"] += int("registered" in edge)
                    counts["registration_updates"] += int(edge.get("registered", False))
            if args.semantics and (entry["keyframe"] or i + 1 == total_frames):
                begin_cleanup = time.perf_counter()
                mapper.refresh_regions(force="corrections" in entry or i + 1 == total_frames)
                if entry["keyframe"]:
                    entry["region_ms"] = region_ms + (time.perf_counter() - begin_cleanup) * 1000
                    region_times.append(entry["region_ms"])
            mapped = time.perf_counter()
            if i % 50 == 0:
                save_map(mapper, entry, run, tracker.pose.tolist())
            timing = [
                inference_ms,
                (received - before) * 1000,
                (tracked - received) * 1000,
                (mapped - tracked) * 1000,
            ]
            timings.append(timing)
            entry["ms"] = timing
            if not total_frames and (i < 5 or i % 25 == 0):
                print(
                    f"Frame {i}, {entry['gaussians']} Gaussians, step {mapper.step}, "
                    f"tracking loss {stats.get('tracking_loss', 0):.5f}, depth loss {entry['weighted_depth_loss']:.5f}"
                )
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            free, total = torch.cuda.mem_get_info()
            peak = max(peak, inference_used, total - free)
            report[peak_key] = allocated / 2**20
            progress_due = total_frames and (i == 0 or (i + 1) % 10 == 0 or i + 1 == total_frames)
            if live_view or (preview and progress_due):
                try:
                    from live_map import publish

                    publish(
                        mapper.model,
                        tracker.pose,
                        entry,
                        rgb,
                        depth,
                        total_frames,
                        (i + 1) / (time.perf_counter() - start),
                        tracker.near_plane,
                        display=display,
                        preview=preview,
                        preview_splats=preview_splats,
                        region_ids=mapper.surface_ids if args.semantics else None,
                    )
                except (OSError, RuntimeError, ValueError, ImportError) as error:
                    print(f"Viewer updates disabled: {error}", flush=True)
                    live_view = False
                    preview = None
            if output:
                from ros_output import write_update

                write_update(output, entry, tracker.pose, mapper.model, total - free, before)
            i += 1
            if progress_due:
                mapping_progress(i, total_frames, entry["gaussians"], start)
    if not valid_count(i, args.frames, interrupted):
        raise RuntimeError(f"Unexpected frame count {i}")
    if total_frames and i > 1 and i % 10 and i != total_frames:
        mapping_progress(i, total_frames, entry["gaussians"], start)
    if interrupted:
        print(f"Replay interrupted after {i} frames. Saving map and metrics.", flush=True)
    if args.semantics and i != total_frames:
        mapper.refresh_regions(force=True)
    save_map(mapper, entry, run, tracker.pose.tolist())
    report.update(
        frames=i,
        interrupted=interrupted,
        steps=mapper.step,
        gaussians=mapper.model.num_points,
        mapping_seconds=time.perf_counter() - start,
    )
    if display is not None:
        report["display_exposure"] = display.orbit
    if keyframe_mode:
        report["keyframes"] = mapper.keyframes
    if args.semantics:
        report["semantics"] = mapper.region_summary()
        report["semantics"]["encoder"] = f"{depth_name} {FOUNDATIONGEO.encoder} layers 5/12/18/24"
        report["semantics"]["projection"] = "fixed random 64D"
        report["semantics"]["embedded"] = int((mapper.memory.weight > 0).sum())
        report["semantics"]["mean_keyframe_ms"] = float(np.mean(region_times))
        report["semantics"]["median_keyframe_ms"] = float(np.median(region_times))
    report["median_ms"] = dict(
        zip(
            ["inference", "wait", "tracking", "mapping"],
            np.median(timings[1:] or timings, axis=0).tolist(),
        )
    )
    # Preserve agreement with the actual input even when the mapper refined depth.
    report["last_frame_reconstruction"] = evaluate(
        mapper, camera, dict(batch, depth_image=input_depth), run
    )
    report["mapper_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    report["sampled_device_peak_mib"] = peak / 2**20


def main(output=None):
    args = parse_args()
    Path.home().mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA Container Toolkit and the selected GPU.")
    if args.check:
        subprocess.run(
            ["ns-train", "gaussian_splatting_slam_rgbd", "--help"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            ["python", "-m", "unittest", "discover", "-s", "/checks", "-p", "*_checks.py", "-v"],
            check=True,
        )
        print("RGB-D mapping checks passed")
        return
    report = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "nvcc": (Path(sys.prefix) / "nvcc-version").read_text().splitlines()[-1],
        "packages": {p: version(p) for p in ("torch", "torchvision", "nerfstudio", "gsplat")},
        "revision": os.environ.get("RGBD_SLAM_REVISION"),
        "splatslam": os.environ["SPLATSLAM_REVISION"],
        "foundationgeo": os.environ.get("FOUNDATIONGEO_REVISION") or None,
    }
    sequence = os.environ.get("SPLATSLAM_SEQUENCE", "fr3-office")
    if not sequence or Path(sequence).name != sequence or sequence in (".", ".."):
        raise ValueError("Invalid sequence name")
    report["sequence"] = sequence
    report["ros2"] = output is not None
    prefix = "fr3" if sequence == "fr3-office" else sequence
    output_dir = os.environ.get("SPLATSLAM_OUTPUT_DIR", "/output")
    run = Path(tempfile.mkdtemp(prefix=f"{prefix}-online-", dir=output_dir))
    print(f"Starting online mapping in {run}")
    with (run / "packages.txt").open("w") as packages:
        subprocess.run(["pip", "freeze", "--all"], check=True, stdout=packages)
    train(args, run, report, output)
    summary = json.dumps(report, allow_nan=False, indent=2)
    (run / "metrics.json").write_text(summary + "\n")
    if os.environ.get("SPLATSLAM_VALIDATION") != "1":
        print(summary, f"\nResults in {run}")


if __name__ == "__main__":
    if "--check" not in sys.argv:
        # The producer handles Ctrl-C. Drain complete frames and save the final map.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    if os.environ.get("SPLATSLAM_ROS") == "1":
        # Only the framed stream reaches the ROS bridge, including with native logging.
        with os.fdopen(os.dup(1), "wb") as stream:
            os.dup2(2, 1)
            main(stream)
            stream.write(b"DONE")
    else:
        main()
