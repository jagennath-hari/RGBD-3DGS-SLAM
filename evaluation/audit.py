"""Audit a complete replay or a cleanly interrupted prefix against the RGB index."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def validated_stamps(rows, report, stamps):
    """Validate every recorded pose against the selection and return its full time grid."""
    interrupted = report.get("interrupted", False)
    require(type(interrupted) is bool, "Invalid interruption flag")
    # Legacy full MonoGS archives omit these two fields.
    start = report.get("start", None if interrupted else 0)
    stride = report.get("stride", None if interrupted else 1)
    require(
        type(start) is int and start == 0 and type(stride) is int and stride > 0,
        "Expected an RGB sequence starting at zero with a positive stride",
    )
    require(
        all(math.isfinite(t) for t in stamps) and all(a < b for a, b in zip(stamps, stamps[1:])),
        "Expected finite increasing RGB timestamps",
    )
    stamps = stamps[::stride]
    frames = report.get("frames")
    require(
        type(frames) is int and 0 < frames == len(rows) <= len(stamps),
        "Invalid RGB frame count",
    )
    require(interrupted or frames == len(stamps), "Incomplete RGB sequence")
    for i, row in enumerate(rows):
        require(
            isinstance(row, dict)
            and type(row.get("index", i)) is int
            and row.get("index", i) == i
            and type(row.get("timestamp")) in (float, int)
            and row["timestamp"] == stamps[i],
            f"RGB mismatch at row {i}",
        )
    return stamps


def coverage_status(frames, total_frames, interrupted):
    return dict(
        interrupted=interrupted,
        partial=frames < total_frames,
        total_frames=total_frames,
        frame_coverage=frames / total_frames,
    )


def rigid(pose):
    if not isinstance(pose, list) or len(pose) != 4 or pose[3] != [0, 0, 0, 1]:
        return False
    if any(not isinstance(row, list) or len(row) != 4 for row in pose):
        return False
    if not all(
        type(value) in (int, float) and math.isfinite(value) for row in pose for value in row
    ):
        return False
    x, y, z = (row[:3] for row in pose[:3])
    cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    return math.dist(cross, z) < 1e-4 and all(abs(math.hypot(*v) - 1) < 1e-4 for v in (x, y, z))


def compose(a, b):
    return [[sum(x * y for x, y in zip(row, column)) for column in zip(*b)] for row in a]


def valid_exposure(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(x) in (float, int) and math.isfinite(x) for x in value)
    )


def replay_profile(report):
    """Translate archived profile labels without changing the recorded metrics."""
    profile = report.get("profile", "splatslam")
    legacy_rgbd = report.get("monogs_native", False)
    require(type(legacy_rgbd) is bool, "Invalid legacy profile flag")
    require(not legacy_rgbd or profile == "monogs-window", "Inconsistent legacy profile")
    if profile == "monogs-window":
        return "splatslam-rgbd" if legacy_rgbd else "splatslam-window"
    if profile == "monogs":
        return "splatslam-keyframes"
    require(
        profile in ("splatslam", "splatslam-keyframes", "splatslam-window", "splatslam-rgbd"),
        "Unknown tracking profile",
    )
    return profile


def audit_graph_keyframe(row, counts, wheels):
    """Account for the factors actually admitted to iSAM2, including fallback edges."""
    i = row["index"]
    rank = row.get("isam_render_rank")
    loops = row.get("isam_loops")
    rejected_loops = row.get("isam_rejected_loops", 0)
    factors = row.get("isam_factors")
    landmarks = row.get("isam_landmarks", 0)
    wheel, visual = row.get("isam_wheel"), row.get("isam_visual")
    rejected = row.get("isam_rejected_step", False)
    sigma = row.get("isam_pose_sigma")
    corrected = "corrections" in row
    require(
        all(type(v) is bool for v in (wheel, visual, rejected))
        and (not wheel or wheels)
        and all(type(n) is int for n in (rank, loops, rejected_loops, factors))
        and 0 <= rank <= 6
        and min(loops, rejected_loops) >= 0
        and loops + rejected_loops <= len(row["revisits"])
        and type(landmarks) is int
        and (landmarks == 0 or (6 <= landmarks <= 12 and not rejected))
        # Each accepted batch adds one vector prior and two reprojections.
        and factors == max(1, wheel + visual) + int(rank > 0) + loops + 3 * (landmarks > 0)
        and (i or not (wheel or visual or rank or loops or rejected or corrected))
        and (not rejected or not (wheel or visual or rank or loops or corrected))
        and isinstance(sigma, list)
        and len(sigma) == 6
        and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in sigma),
        f"Invalid iSAM2 update at {i}",
    )
    require(
        ("isam_render_count" in row) == bool(rank)
        and (not rank or (type(row["isam_render_count"]) is int and row["isam_render_count"] > 0)),
        f"Invalid render support at {i}",
    )
    steps, views = row.get("graph_refinement_steps", 0), row.get("graph_refinement_views", 0)
    require(
        ("graph_refinement_steps" in row) == ("graph_refinement_views" in row) == corrected
        and type(steps) is int
        and 0 <= steps <= (2 if loops else 1)
        and type(views) is int
        and 0 <= views <= 2
        and (not steps or views),
        f"Invalid graph refinement at {i}",
    )
    counts["keyframes"] += 1
    counts["rendered"] += int(rank > 0)
    counts["factors"] += factors
    counts["loops"] += loops
    counts["corrections"] += int(corrected)
    counts["refinement_steps"] += steps


def _audit_score(check, mode, loops, problem):
    loop_only = mode != "validate-graph"
    accepted = check["accepted"]
    if check.get("reason") == "support":
        require(not accepted, problem)
    else:
        if mode == "validate-xfeat":
            matches = check.get("matches")
            require(type(matches) is int and 12 * loops <= matches <= 128 * loops, problem)
            maximum = math.inf
        else:
            maximum = (0.5 if loop_only else 6.0) + 1e-6
        before, after = check.get("before"), check.get("after")
        require(
            check.get("reason") == ("pass" if accepted else "residual")
            and type(check.get("views")) is int
            and (check["views"] == 2 * loops if loop_only else 2 <= check["views"] <= 2 + loops)
            and all(
                type(x) in (float, int) and math.isfinite(x) and 0 <= x <= maximum
                for x in (before, after)
            ),
            problem,
        )
        # A view-specific regression can veto an otherwise acceptable mean.
        if mode == "validate-xfeat":
            bound = before + 0.25
        else:
            bound = (before + 0.001 if loop_only else 1.01 * before + 0.005) + 1e-6
        require(not accepted or after <= bound, problem)


def _audit_fusion(check, loops, problem):
    """Validate each source independently, including abstentions and the first veto."""
    sources = ("xfeat", "depth", "wheel")
    for name in sources:
        result = check.get(name)
        require(isinstance(result, dict) and type(result.get("accepted")) is bool, problem)
    veto = next((name for name in sources if not check[name]["accepted"]), None)
    require(
        check["accepted"] == (veto is None) and check.get("reason") == (veto or "pass"), problem
    )

    xfeat, depth, wheel = (check[name] for name in sources)
    _audit_score(xfeat, "validate-xfeat", loops, problem)
    strong = xfeat["accepted"] and xfeat["after"] < 0.5 * xfeat["before"]
    corroborated = False
    if depth.get("reason") == "support":
        require(not depth["accepted"], problem)
    else:
        samples = depth.get("samples")
        before, after = depth.get("before"), depth.get("after")
        require(
            type(samples) is int
            and samples >= 128 * loops
            and type(depth.get("views")) is int
            and depth["views"] == 2 * loops
            and all(type(x) in (float, int) and 0 <= x <= 0.150001 for x in (before, after)),
            problem,
        )
        if before > 0.075:
            require(depth.get("reason") == "uncertain" and depth["accepted"], problem)
        else:
            require(depth.get("reason") == ("pass" if depth["accepted"] else "residual"), problem)
            require(not depth["accepted"] or after <= before + (0.02 if strong else 0.002), problem)
        corroborated = strong and depth["accepted"] and after < before

    segments = wheel.get("segments")
    require(type(segments) is int and segments >= 0, problem)
    if not segments:
        require(wheel.get("reason") == "unavailable" and wheel["accepted"], problem)
    elif wheel.get("reason") == "invalid":
        require(not wheel["accepted"], problem)
    else:
        before, after = wheel.get("before"), wheel.get("after")
        require(
            wheel.get("component") in ("translation", "yaw")
            and all(
                type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (before, after)
            )
            and wheel["accepted"] == (after <= before + (2.0 if corroborated else 1.0))
            and wheel.get("reason") == ("pass" if wheel["accepted"] else "residual"),
            problem,
        )


def _audit_validation(row, mode):
    """Only an accepted trial can produce a map correction, including motion-only retries."""
    loop_only = mode != "validate-graph"
    checks = row.get("isam_validation", [])
    problem = f"Invalid graph validation at {row['index']}"
    require(isinstance(checks, list) and len(checks) <= (1 if loop_only else 2), problem)
    for n, check in enumerate(checks):
        require(isinstance(check, dict), problem)
        accepted, loops = check.get("accepted"), check.get("loops")
        require(
            type(accepted) is bool
            and type(loops) is int
            and 0 <= loops <= len(row["revisits"])
            and (not loop_only or loops > 0)
            and (not n or (checks[0]["loops"] > 0 and loops == 0))
            and (not accepted or (loops == row["isam_loops"] and n == len(checks) - 1))
            and (accepted or loops <= row.get("isam_rejected_loops", 0)),
            problem,
        )
        if mode == "validate-fusion":
            _audit_fusion(check, loops, problem)
        else:
            _audit_score(check, mode, loops, problem)
    committed = int(row["isam_loops"] > 0 if loop_only else "corrections" in row)
    require(sum(c["accepted"] for c in checks) == committed, problem)
    return len(checks), len(checks) - committed


def final_rows(rows, report):
    """Replay only logged, causal camera updates. Leave the online rows untouched."""
    profile = replay_profile(report)
    rgbd = profile == "splatslam-rgbd"
    ba = report.get("bundle_adjustment", False)
    exposure = report.get("exposure_adjustment", False)
    require(all(type(x) is bool for x in (ba, exposure)), "Invalid adjustment flags")
    require(report.get("pose_window", 3 if ba else 0) == (3 if ba else 0), "Invalid pose window")
    require(not rgbd or (ba and exposure), "RGB-D preset requires pose and exposure updates")
    require(
        not (ba or exposure) or profile in ("splatslam-window", "splatslam-rgbd"),
        "Camera adjustment requires a joint window",
    )
    revisit = report.get("revisit", False)
    require(
        type(revisit) is bool
        and (not revisit or (rgbd and report.get("motion_mode") == "orb-xfeat")),
        "Revisits require the RGB-D preset with orb-xfeat",
    )
    graph = report.get("splat_graph", False)
    experiments = report.get("experiments") or []
    modes = ("validate-graph", "validate-loops", "validate-xfeat", "validate-fusion")
    selected = [mode for mode in modes if mode in experiments]
    require(len(selected) <= 1, "Conflicting graph checks")
    validate = selected[0] if selected else None
    require(not validate or graph, "Graph validation requires a graph")
    checks = vetoes = 0
    wheels = report.get("wheel_odometry", False)
    require(
        type(graph) is bool
        and ("graph_counts" in report) == graph
        and (
            not graph
            or (
                revisit
                and isinstance(report["graph_counts"], dict)
                and type(wheels) is bool
                and (not wheels or report.get("wheel_fusion") == "joint")
            )
        ),
        "Invalid splat graph configuration",
    )
    counts = dict(keyframes=0, rendered=0, factors=0, loops=0, corrections=0, refinement_steps=0)
    result = []
    active = []
    owners = []
    corrections = 0
    pose_updates = exposure_updates = 0
    for i, row in enumerate(rows):
        require(
            isinstance(row, dict) and type(row.get("index")) is int and row["index"] == i,
            f"Invalid frame index at {i}",
        )
        result.append(row.copy())
        require(
            (graph and row.get("keyframe") is True)
            or not any(key.startswith(("isam_", "graph_refinement_")) for key in row),
            f"Unexpected graph metadata at {i}",
        )
        if not revisit:
            require(
                "corrections" not in row and "revisits" not in row, f"Unexpected revisit at {i}"
            )
        updates = row.get("keyframe_updates", [])
        require(isinstance(updates, list), f"Invalid keyframe updates at {i}")
        require(("exposure" in row) == exposure, f"Unexpected exposure state at {i}")
        if exposure:
            require(valid_exposure(row["exposure"]), f"Invalid exposure at {i}")
            require(i > 0 or row["exposure"] == [0, 0], "First exposure must be anchored")
        if not (ba or exposure):
            require(not updates, f"Unexpected camera updates at {i}")
            continue

        # Active IDs are newest first. An evicted view cannot return as an adjustable view.
        ids = row.get("active_keyframes")
        new = row.get("keyframe")
        require(type(new) is bool and (i or new), f"Invalid keyframe flag at {i}")
        require(
            isinstance(ids, list)
            and 1 <= len(ids) == row.get("window") <= 8
            and all(type(j) is int for j in ids),
            f"Invalid active window at {i}",
        )
        if new:
            require(
                ids[0] == i and ids[1:] == [j for j in active if j in ids],
                f"Invalid keyframe insertion at {i}",
            )
        else:
            require(ids == active, f"Unexpected window change at {i}")
        active = ids
        adjustable = [j for j in active if j != 0] if new or rgbd else []
        poses = set(adjustable[:3]) if ba else set()
        exposures = set(adjustable) if exposure else set()
        seen = set()
        for change in updates:
            require(
                isinstance(change, dict) and type(change.get("index")) is int,
                f"Invalid camera update at {i}",
            )
            j = change["index"]
            require(j in poses | exposures and j not in seen, f"Invalid camera target {j} at {i}")
            seen.add(j)
            require(
                ("world_from_cv" in change) == (j in poses)
                and ("exposure" in change) == (j in exposures),
                f"Unexpected camera parameters for {j} at {i}",
            )
            if j in poses:
                require(rigid(change["world_from_cv"]), f"Invalid adjusted pose {j} at {i}")
                result[j]["world_from_cv"] = change["world_from_cv"]
                pose_updates += 1
            if j in exposures:
                require(valid_exposure(change["exposure"]), f"Invalid adjusted exposure {j} at {i}")
                result[j]["exposure"] = change["exposure"]
                exposure_updates += 1
        require(seen == poses | exposures, f"Incomplete camera updates at {i}")
        owners.append((owners[-1] if owners else -1) + int(new))
        require(
            ("revisits" in row) == (revisit and new) and isinstance(row.get("revisits", []), list),
            f"Unexpected revisit at {i}",
        )
        if "isam_landmarks" in row:
            require(
                graph and new and "landmark-graph" in experiments and counts["keyframes"] >= 2,
                f"Unexpected landmark batch at {i}",
            )
        if graph and new:
            audit_graph_keyframe(row, counts, wheels)
            if validate:
                checked, vetoed = _audit_validation(row, validate)
                checks += checked
                vetoes += vetoed
            else:
                require("isam_validation" not in row, f"Unexpected graph validation at {i}")
        if "corrections" in row:
            deltas = row["corrections"]
            # Unlike loop-only optimization, iSAM2 can move cameras from
            # odometry and frozen RGB-D factors alone.
            require(
                new
                and (graph or row.get("revisits"))
                and isinstance(deltas, list)
                and len(deltas) == owners[-1] + 1
                and all(rigid(delta) for delta in deltas),
                f"Invalid corrections at {i}",
            )
            # Each frame moves with the last keyframe up to it.
            for past, owner in zip(result, owners):
                past["world_from_cv"] = compose(deltas[owner], past["world_from_cv"])
            corrections += 1
    if graph:
        recorded = report["graph_counts"]
        require(
            counts == recorded and all(type(x) is int for x in recorded.values()),
            "Graph counts differ from trajectory",
        )
    if validate:
        recorded = report.get("experiment_counts", {})
        for name, expected in (("graph_checks", checks), ("graph_vetoes", vetoes)):
            require(
                isinstance(recorded, dict)
                and type(recorded.get(name)) is int
                and recorded[name] == expected,
                f"Invalid {name} count",
            )
    return result, dict(
        profile=profile,
        bundle_adjustment=ba,
        exposure_adjustment=exposure,
        pose_updates=pose_updates,
        exposure_updates=exposure_updates,
        map_corrections=corrections,
        revised_poses=sum(r["world_from_cv"] != f["world_from_cv"] for r, f in zip(rows, result)),
        revised_exposures=sum(r.get("exposure") != f.get("exposure") for r, f in zip(rows, result)),
    )


def replay_timing(stamps, seconds):
    require(len(stamps) and math.isfinite(seconds) and seconds > 0, "Invalid timing interval")
    if len(stamps) == 1:
        return dict(source_duration_s=0.0, source_hz=None, real_time_factor=None)
    duration = float(stamps[-1] - stamps[0])
    require(math.isfinite(duration) and duration > 0, "Invalid timing interval")
    return {
        "source_duration_s": duration,
        "source_hz": (len(stamps) - 1) / duration,
        "real_time_factor": duration / seconds,
    }


def audit_receipts(path, rows):
    """Match the observer's monotonic receipt times by exact published stamp."""
    stamps = [round(row["timestamp"] * 1e9) for row in rows]
    all_stamps = set(stamps)
    require(len(all_stamps) == len(rows), "Duplicate source timestamps")
    expected = dict.fromkeys(("odom", "path", "/tf", "rgb", "depth", "camera_info"), all_stamps)
    expected["metrics/frame"] = set(range(len(rows)))
    expected["points"] = {
        stamp for i, stamp in enumerate(stamps) if i % 5 == 0 or rows[i].get("keyframe")
    }
    received = {name: {} for name in expected}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            name = row["topic"]
            key = int(row["stamp_ns_or_index"])
            when = float(row["received_s"])
            require(name in expected and key in expected[name], f"Foreign {name} sample {key}")
            require(
                math.isfinite(when) and key not in received[name], f"Invalid {name} sample {key}"
            )
            received[name][key] = when
    require(all(received.values()), "Missing ROS topic")
    odom = received["odom"]
    times = list(odom.values())
    if len(rows) > 1:
        require(len(times) >= 2 and times[-1] > times[0], "Insufficient odometry timing data")

    def summary(values):
        require(values, "No paired ROS messages")
        return {
            "p50": median(values),
            "p95": quantiles(values, n=100, method="inclusive")[94]
            if len(values) > 1
            else values[0],
            "max": max(values),
        }

    return {
        "received": {name: len(items) for name, items in received.items()},
        "missing": {name: len(keys - received[name].keys()) for name, keys in expected.items()},
        "odom_hz": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
        "odom_gap_ms": summary([(b - a) * 1000 for a, b in zip(times, times[1:])])
        if len(times) > 1
        else None,
        "delivery_skew_ms": {
            name: summary([abs(items[k] - odom[k]) * 1000 for k in odom.keys() & items.keys()])
            for name, items in received.items()
            if name in ("rgb", "depth")
        },
    }


def verify(run, index, receipts=None, *, stride=1):
    stamps = [
        float(line.split()[0])
        for line in index.read_text().splitlines()
        if line.partition("#")[0].strip()
    ]
    report = json.loads((run / "metrics.json").read_text())
    require("start" in report and "stride" in report, "Missing RGB selection settings")
    require(report["mapping_steps"] > 0 and report["tracking_steps"] > 0, "Invalid update budget")
    rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    require(report["stride"] == stride, "Replay stride differs from requested stride")
    stamps = validated_stamps(rows, report, stamps)
    interrupted = report.get("interrupted", False)
    if receipts:
        require(report.get("ros2"), "Expected ROS telemetry enabled")
    count = added = removed = unsupported = 0
    losses = []
    tracking_ms = []
    fixed_camera = report.get("intrinsics_source", "").partition(" ")[2].startswith("fixed")
    _, revisions = final_rows(rows, report)
    profile = revisions["profile"]
    reference = profile != "splatslam"
    near = report.get("tracking_near_m", 0.01)
    require(near in (0.01, 0.2) and (reference or near == 0.01), "Invalid tracking near plane")
    flags = (
        "stable_projection",
        "adaptive_seeds",
        "densify",
        "raster_overlap",
        "scheduled_pruning",
    )
    options = {k: report.get(k, False) for k in flags}
    require(
        all(type(x) is bool and (reference or not x) for x in options.values()),
        "Invalid refinement options",
    )
    rgbd = profile == "splatslam-rgbd"
    policy = report.get("pruning_policy", "initial" if options["scheduled_pruning"] else None)
    if rgbd:
        if report["profile"] == "monogs-window" and policy == "monogs":
            policy = "rgbd"
        require(
            all(options.values()) and near == 0.2 and policy == "rgbd", "Incomplete RGB-D preset"
        )
    else:
        require(
            policy in ("initial", "selective") if options["scheduled_pruning"] else policy is None,
            "Invalid pruning policy",
        )
    operations = dict(cloned=0, split=0, density_pruned=0, opacity_reset=0)
    spacing = report.get("seed_spacing", 8)
    require(type(spacing) is int and spacing > 0, "Invalid Gaussian seed spacing")
    enabled = report.get("motion_prior", not reference)
    mode = report.get("motion_mode", "last" if enabled else None)
    modes = (None, "last", "smooth", "regularized", "raster", "orb-pnp", "orb-xfeat")
    require(mode in modes, "Unknown motion mode")
    require(enabled is bool(mode) and (reference or mode == "last"), "Invalid motion mode")
    wheels = report.get("wheel_odometry", False)
    require(
        type(wheels) is bool and (not wheels or mode in ("orb-pnp", "orb-xfeat")),
        "Invalid wheel odometry configuration",
    )
    weight = report.get("motion_weight", 0.0)
    require(weight == (10.0 if mode == "regularized" else 0.0), "Unexpected motion penalty")
    rotation_keyframes = report.get("rotation_keyframes", False)
    require(
        type(rotation_keyframes) is bool and (reference or not rotation_keyframes),
        "Invalid rotation keyframe policy",
    )
    last_keyframe = 0
    if reference:
        require(fixed_camera and report["window"] == 8, "Invalid reference camera or window")
        require(report["init_steps"] == 1050, "Invalid initialization budget")
        require(report["keyframe_steps"] >= report["mapping_steps"], "Invalid keyframe budget")
    latest_poses = {}
    updates = keyframes = renders = 0
    refinements = []
    for i, row in enumerate(rows):
        require(rigid(row["world_from_cv"]), f"Invalid rigid pose at row {i}")
        require(
            all(math.isfinite(x) and x > 0 for x in row["intrinsics"]), f"Invalid camera at {i}"
        )
        if fixed_camera:
            require(row["intrinsics"] == rows[0]["intrinsics"], f"Fixed camera changed at {i}")
        if reference:
            new = row["keyframe"]
            require(type(new) is bool and (i > 0 or new), f"Invalid keyframe flag at {i}")
            keyframes += int(new)
            require(row["keyframes"] == keyframes, f"Keyframe count mismatch at {i}")
            before = rows[i - 1]["window"] if i else 0
            if new:
                last_keyframe = i
            elif rotation_keyframes and before == report["window"] and i - last_keyframe >= 5:
                # Independently check the angular bound on skipped keyframes using
                # camera-to-world poses. Allow small float32 roundoff at the cutoff.
                current = row["world_from_cv"]
                last = latest_poses.get(last_keyframe, rows[last_keyframe]["world_from_cv"])
                trace = sum(current[r][c] * last[r][c] for r in range(3) for c in range(3))
                require(trace >= 1 + 2 * math.cos(0.1) - 1e-5, f"Missed rotation keyframe at {i}")
            require(
                1 <= row["window"] <= min(keyframes, report["window"])
                and before <= row["window"] <= before + int(new),
                f"Invalid active window at {i}",
            )
            for change in row.get("keyframe_updates", []):
                if "world_from_cv" in change:
                    latest_poses[change["index"]] = change["world_from_cv"]
            budget = report["keyframe_steps"] if new else report["mapping_steps"]
            if i == 0:
                budget = report["init_steps"]
            require(row["mapping_iterations"] == budget, f"Invalid mapping budget at {i}")
            if profile in ("splatslam-window", "splatslam-rgbd"):
                views = row["window"] + min(2, keyframes - row["window"]) if (new or rgbd) else 1
                require(row["mapping_views"] == views * budget, f"Invalid window replay at {i}")
            else:
                require(row.get("mapping_views", budget) == budget, f"Invalid replay at {i}")
            renders += row.get("mapping_views", budget)
            updates += budget
            if i and not row.get("tracking_skipped"):
                n = row["tracking_iterations"]
                require(
                    type(n) is int and 1 <= n <= report["tracking_steps"],
                    f"Invalid tracking budget at {i}",
                )
                refinements.append(n)
        else:
            updates = 60 + (i + 1) * report["mapping_steps"]
            require(row["window"] == min(i + 1, report["window"]), f"Replay window mismatch at {i}")
        require(row["step"] == updates, f"Update mismatch at {i}")
        require(
            all(math.isfinite(row[key]) for key in ("rgb_loss", "weighted_depth_loss")),
            f"Invalid mapping losses at {i}",
        )
        if i:
            timing = row["ms"]
            require(
                len(timing) == 4 and all(math.isfinite(ms) and ms >= 0 for ms in timing),
                f"Invalid stage timings at {i}",
            )
            tracking_ms.append(timing[2])
            source = row.get("motion_source")
            pnp = row.get("pnp_used")
            if source is not None:
                require(
                    wheels
                    and source in ("wheels", "points", "visual")
                    and pnp is (source != "wheels"),
                    f"Inconsistent motion source at {i}",
                )
            inliers = row.get("pnp_inliers")
            if row.get("tracking_rejected") or row.get("tracking_skipped"):
                require(
                    mode in ("orb-pnp", "orb-xfeat") and type(inliers) is int and inliers >= 0,
                    f"Invalid pose support at {i}",
                )
            if row.get("tracking_rejected"):
                require(
                    report.get("revisit") and pnp is True and inliers >= 100,
                    f"Unsupported pose at {i}",
                )
            if row.get("tracking_skipped"):
                require(
                    source == "wheels" or (pnp is True and inliers >= 40),
                    f"Unsupported pose at {i}",
                )
            else:
                require(
                    math.isfinite(row["tracking_initial"])
                    and row["tracking_initial"] >= 0
                    and math.isfinite(row["tracking_loss"])
                    and row["tracking_loss"] >= 0
                    and (rgbd or row["tracking_loss"] <= row["tracking_initial"])
                    and row["tracking_support"] >= 0.025,
                    f"Invalid tracking result at {i}",
                )
                if rgbd:
                    require(
                        math.isfinite(row["rendered_median_m"]) and row["rendered_median_m"] > 0,
                        f"Invalid rendered depth at {i}",
                    )
                losses.append(row["tracking_loss"])
        if options["densify"] or options["scheduled_pruning"]:
            for key in operations:
                enabled = options["densify" if key in ("cloned", "split") else "scheduled_pruning"]
                value = row[key]
                require(
                    type(value) is int and value >= 0 and (enabled or value == 0),
                    f"Invalid {key} count at {i}",
                )
                operations[key] += value
            require(row["cloned"] + 2 * row["split"] <= row["added"], f"Missing children at {i}")
            require(
                row["split"] + row["density_pruned"] + row["unsupported_pruned"] <= row["removed"],
                f"Missing removals at {i}",
            )
        count += row["added"] - row["removed"]
        added += row["added"]
        removed += row["removed"]
        unsupported += row["unsupported_pruned"]
        require(
            count == row["gaussians"] and 0 < count <= report["max_points"], f"Map mismatch at {i}"
        )
        require(0 <= row["unsupported_pruned"] <= row["removed"], f"Invalid removals at {i}")
    if reference:
        require(report["keyframes"] == keyframes, "Final keyframe count mismatch")
    require(
        count == report["gaussians"] and report["steps"] == rows[-1]["step"], "Final map mismatch"
    )
    stage_medians = dict(report.get("median_ms") or {})
    if tracking_ms:
        reported = stage_medians.get("tracking")
        require(
            type(reported) in (int, float) and math.isclose(median(tracking_ms), reported),
            "Reported median tracking time differs from the trajectory",
        )
    else:
        # The first pose is anchored. No tracking iteration has run yet.
        stage_medians["tracking"] = None
    for name in ("map.pt", "last-frame.png", "last-frame-depth.png", "last-frame-depth-m.npy"):
        require((run / name).stat().st_size > 0, f"Missing {name}")
    print(
        json.dumps(
            dict(
                **revisions,
                tracking_near_m=near,
                pruning_policy=policy,
                **options,
                **operations,
                motion_mode=mode,
                wheel_odometry=wheels,
                rotation_keyframes=rotation_keyframes,
                seed_spacing=spacing,
                keyframes=keyframes if reference else None,
                median_pose_updates=median(refinements) if refinements else None,
                frames=len(rows),
                **coverage_status(len(rows), len(stamps), interrupted),
                stride=stride,
                tracked=len(losses),
                updates=report["steps"],
                mapping_views=renders if reference else updates,
                gaussians=count,
                added_including_seed=added,
                removed=removed,
                unsupported_pruned=unsupported,
                median_tracking_loss=median(losses) if losses else None,
                worst_tracking_loss=max(losses, default=None),
                median_ms=stage_medians,
                tracking_p95_ms=(
                    quantiles(tracking_ms, n=100, method="inclusive")[94]
                    if len(tracking_ms) > 1
                    else next(iter(tracking_ms), None)
                ),
                ros2=report.get("ros2", False),
                ros_delivery=audit_receipts(receipts, rows) if receipts else None,
                **replay_timing(stamps[: len(rows)], report["mapping_seconds"]),
                loop_seconds=report["mapping_seconds"],
                loop_fps=len(rows) / report["mapping_seconds"],
                sampled_device_peak_mib=report["sampled_device_peak_mib"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("rgb_index", type=Path)
    parser.add_argument("--ros-receipts", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    verify(args.run, args.rgb_index, args.ros_receipts, stride=args.stride)
