"""Measure live SplatSLAM latency and frame selection at the FR3 camera rate.

Run from a warmed checkout with the FR3 Office RGB data and an idle ROS domain.
The host needs Python 3 and NumPy, plus SciPy for offline motion scoring.
"""

import argparse
import bisect
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOPIC = "/integration_stress/camera"
FRAMES = 750


def publish():
    """Run inside the predictor image on CPU. Mount only the RGB input files."""
    import cv2
    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo, Image

    # Predecode so disk jitter does not set the simulated camera rate.
    frames = []
    for line in Path("/input/rgb.txt").read_text().splitlines():
        row = line.partition("#")[0].strip()
        if not row:
            continue
        stamp, path = row.split()
        if Path(path).parent != Path("rgb"):
            raise ValueError("Expected an RGB path")
        bgr = cv2.imread(str(Path("/input") / path))
        if bgr is None or bgr.shape != (480, 640, 3):
            raise ValueError(f"Invalid image {path}")
        image = Image(
            height=480, width=640, encoding="bgr8", step=1920, data=array("B", bgr.tobytes())
        )
        frames.append((float(stamp), image))
        if len(frames) == FRAMES:
            break
    if len(frames) != FRAMES:
        raise ValueError(f"Need {FRAMES} consecutive RGB frames")

    rclpy.init(args=[])
    node = rclpy.create_node("splatslam_camera_stress")
    pub = node.create_publisher(Image, TOPIC, 1)
    clock = time.perf_counter
    received = {"rgb": [], "camera_info": [], "odom": []}
    with Path("/results/events.jsonl").open("w", buffering=1) as log:

        def record(*values):
            log.write(json.dumps(values) + "\n")

        def observe(topic, message):
            now = clock()
            stamp = message.header.stamp
            ns = stamp.sec * 10**9 + stamp.nanosec
            record(topic, ns, now)
            received[topic].append(ns)

        def send(index):
            image = frames[max(index, 0)][1]
            ns = time.time_ns()
            image.header.stamp.sec, image.header.stamp.nanosec = divmod(ns, 10**9)
            now = clock()
            pub.publish(image)
            record("source", ns, now, index, clock() - now)

        def wait_until(target):
            while clock() < target:
                rclpy.spin_once(node, timeout_sec=max(0, min(target - clock(), 0.05)))

        try:
            for topic, kind in (("rgb", Image), ("camera_info", CameraInfo), ("odom", Odometry)):
                node.create_subscription(
                    kind, "/splatslam/" + topic, lambda m, t=topic: observe(t, m), 32
                )
            deadline = clock() + 120
            while not pub.get_subscription_count():
                if clock() >= deadline:
                    raise TimeoutError("Predictor never subscribed. Check the model cache.")
                wait_until(clock() + 0.05)

            # Preserve startup backlog. The first 30 poses warm up inference,
            # Gaussian initialization and Docker transport before measuring motion.
            start = clock()
            warm = 0
            while len(received["odom"]) < 30:
                wait_until(start + warm / 30)
                send(-1)
                warm += 1
                if clock() - start > 100:
                    raise TimeoutError("Missing warmup odometry")
            start = clock() + 1 / 30
            print(f"Warmup sent {warm} images. Starting motion.", flush=True)
            for index, (stamp, _) in enumerate(frames):
                wait_until(start + (stamp - frames[0][0]))
                send(index)
            end = clock()
            record("end", 0, end)
            last = frames[-1][1].header.stamp
            last_ns = last.sec * 10**9 + last.nanosec
            # Include delayed poses for frames captured during the motion window.
            while clock() - end < 40:
                if (
                    received["camera_info"]
                    and received["camera_info"][-1] == received["odom"][-1]
                    and abs(received["odom"][-1] - last_ns) < 1000
                    and clock() - end > 1
                ):
                    break
                rclpy.spin_once(node, timeout_sec=0.05)
            record("drain", 0, clock())
            Path("/results/done").touch()
            deadline = clock() + 10
            while pub.get_subscription_count() and clock() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


def percentiles(values):
    return dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist()))


def score_motion(path, indices, data):
    """Use original recording times for selected moving frames, never the wall-clock stamps."""
    trajectory = runpy.run_path(str(ROOT / "tests/evaluate-splatslam-trajectory.py"))
    rgb = np.loadtxt(data / "rgb.txt", usecols=0, ndmin=1)[:FRAMES]
    if len(rgb) != FRAMES or not np.isfinite(rgb).all() or (np.diff(rgb) <= 0).any():
        raise ValueError("Expected the original FR3 RGB index")
    indices = np.asarray(indices)
    keep = indices >= 0
    moving = indices[keep]
    if len(moving) < 3 or (np.diff(moving) <= 0).any():
        raise ValueError("Need at least three ordered moving frames for scoring")
    times = rgb[moving]
    result = dict(
        start_index=int(moving[0]),
        end_index=int(moving[-1]),
        capture_coverage=len(moving) / FRAMES,
        selected=len(moving),
        observed_span_s=float(times[-1] - times[0]),
    )
    _, _, online = trajectory["load_run"](path.parent)
    _, _, final = trajectory["load_run"](path.parent, final=True)
    # Odometry propagates a current keyframe's local adjustment immediately.
    # Later keyframe revisions appear only in the final trajectory.
    emitted = online.copy()
    for i, line in enumerate(path.read_text().splitlines()):
        for update in json.loads(line).get("keyframe_updates", ()):
            if update["index"] == i and "world_from_cv" in update:
                emitted[i] = update["world_from_cv"]
    for key, poses in (("online", online), ("emitted", emitted), ("final", final)):
        result[key], _ = trajectory["score_trajectory"](
            moving, times, poses[keep], data / "groundtruth.txt"
        )
    return result


def summarize(run, score_data=None):
    """Pair by capture stamp and time publication to callback on one monotonic clock."""
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    sent = [row[1:] for row in events if row[0] == "source"]
    keys = [row[0] for row in sent]
    if any(a >= b for a, b in zip(keys, keys[1:])):
        raise ValueError("Camera time moved backwards")
    moving = [row for row in sent if row[2] >= 0]
    if [row[2] for row in moving] != list(range(FRAMES)):
        raise ValueError("Incomplete moving sequence")
    start, end = moving[0][1], moving[-1][1]
    duration = end - start
    if duration <= 0:
        raise ValueError("Invalid duration")

    def match(ns):
        # ROS sec/nanosec passes through the mapper's float64 sensor timestamp.
        i = bisect.bisect_left(keys, ns)
        j = min(range(max(0, i - 1), min(i + 1, len(keys))), key=lambda k: abs(keys[k] - ns))
        if abs(keys[j] - ns) >= 1000:
            raise ValueError("Unknown sensor stamp. Check for other ROS publishers.")
        return sent[j][2], sent[j][1]

    report = dict(
        sent=len(moving),
        duration=duration,
        send_hz=(len(moving) - 1) / duration,
        warmup_frames=len(sent) - len(moving),
        warmup_duration=start - sent[0][1],
        publish_ms=percentiles([row[3] * 1000 for row in moving]),
    )
    observed = {}
    for topic in ("rgb", "camera_info", "odom"):
        rows = [(*match(ns), t) for k, ns, t, *_ in events if k == topic]
        timed = [row for row in rows if row[0] >= 0]
        ids = [row[0] for row in timed]
        if len(ids) < 2:
            raise ValueError(f"Insufficient {topic} output during motion")
        if len(ids) != len(set(ids)) or any(t < capture for _, capture, t in timed):
            raise ValueError(f"Duplicate or acausal {topic} receipt")
        observed[topic] = set(ids)
        report[topic] = dict(
            warmup_before_motion=sum(t < start for _, _, t in rows),
            warmup_during_motion=sum(i < 0 and t >= start for i, _, t in rows),
            count=len(timed),
            unique=len(set(ids)),
            dropped=len(moving) - len(set(ids)),
            drop_pct=100 * (1 - len(set(ids)) / len(moving)),
            effective_hz=len(timed) / duration,
            received_during_motion_hz=sum(start <= t < end for _, _, t in rows) / duration,
            after_stop=sum(t > end for _, _, t in rows),
            latency_ms=percentiles([(t - capture) * 1000 for _, capture, t in timed]),
            frame_gaps=percentiles(np.diff(ids)),
            first_ms=(timed[0][2] - start) * 1000,
            drain_ms=(timed[-1][2] - end) * 1000,
        )
    report["rgb_odom_intersection"] = len(observed["rgb"] & observed["odom"])
    (path,) = run.glob("live-online-*/trajectory.jsonl")
    metrics = json.loads(path.with_name("metrics.json").read_text())
    logs = [json.loads(line) for line in path.read_text().splitlines()]
    if len(logs) != metrics["frames"] or not metrics["ros2"]:
        raise ValueError("Incomplete live trajectory")
    ids = [match(round(row["timestamp"] * 1e9))[0] for row in logs]
    active = [i for i in ids if i >= 0]
    report["log"] = dict(
        count=len(ids),
        moving_count=len(active),
        matched_odom=sum(i in observed["odom"] for i in active),
        accepted_indices=active,
    )
    if score_data is not None:
        report["motion"] = score_motion(path, ids, score_data)
    return report


def launch(args):
    run = Path(tempfile.mkdtemp(prefix="stress-", dir=args.output))
    print(f"Stress results in {run}", flush=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain), IMAGE_TAG=f"stress{args.domain}")
    image = env.get("IMAGE_PREFIX", "rgbd-3dgs-slam") + "/unidepth-trt:" + env["IMAGE_TAG"]
    command = [
        str(ROOT / "scripts/start-splatslam.sh"),
        "--gpu",
        str(args.gpu),
        "--rgb-topic",
        TOPIC,
        "--output",
        str(run),
    ]
    if args.tracking_steps is not None:
        command.extend(["--tracking-steps", str(args.tracking_steps)])
    if args.motion_prior:
        command.extend(["--motion-prior", args.motion_prior])
    source = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--network",
        "host",
        "--ipc",
        "host",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-e",
        "ROS_DOMAIN_ID",
        "-v",
        f"{args.data}/rgb:/input/rgb:ro",
        "-v",
        f"{args.data}/rgb.txt:/input/rgb.txt:ro",
        "-v",
        f"{Path(__file__).resolve()}:/stress.py:ro",
        "-v",
        f"{run}:/results",
        "--entrypoint",
        "bash",
        image,
        "ros_entry.sh",
        "/stress.py",
        "--publish",
    ]
    options = dict(env=env, stderr=subprocess.STDOUT, start_new_session=True)
    with (run / "observer.log").open("w") as observer, (run / "launch.log").open("w") as log:
        subprocess.run(command + ["--build-only"], stdout=log, check=True, **options)
        processes = []
        try:
            processes.append(subprocess.Popen(source, stdout=observer, **options))
            processes.append(subprocess.Popen(command, stdout=log, **options))
            deadline = time.monotonic() + 310
            while not (run / "done").exists():
                if time.monotonic() > deadline or any(p.poll() is not None for p in processes):
                    raise RuntimeError(f"Live test stopped early. See {run} logs.")
                time.sleep(0.2)
            os.killpg(processes[1].pid, signal.SIGINT)
            for process in reversed(processes):
                if process.wait(timeout=65):
                    raise RuntimeError(f"Live test failed. See {run} logs.")
        finally:
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=70)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--domain", type=int, default=88)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/rgbd_dataset_freiburg3_long_office_household",
        help="FR3 Office sequence directory",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output/splatslam")
    parser.add_argument(
        "--summarize",
        type=Path,
        help="Recompute a previous stress directory without launching Docker",
    )
    parser.add_argument("--tracking-steps", type=int, help="Override the live tracking budget")
    parser.add_argument("--motion-prior", choices=("last", "smooth", "regularized", "raster"))
    parser.add_argument(
        "--score-motion",
        action="store_true",
        help="With --summarize only, score selected frames offline using FR3 groundtruth.txt",
    )
    args = parser.parse_args()
    if args.score_motion and not args.summarize:
        parser.error("--score-motion requires a completed --summarize RUN")
    if args.summarize and (args.motion_prior or args.tracking_steps is not None):
        parser.error("Tracking options are only valid for a new test")
    run = args.summarize
    if not run:
        args.data = args.data.resolve()
        if not (args.data / "rgb").is_dir() or not (args.data / "rgb.txt").is_file():
            parser.error("Missing FR3 RGB data")
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        run = launch(args)
    report = summarize(run, args.data if args.score_motion else None)
    if args.score_motion:
        (run / "trajectory-motion.json").write_text(json.dumps(report["motion"], indent=2) + "\n")
    (run / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--publish"]:
        publish()
    else:
        main()
