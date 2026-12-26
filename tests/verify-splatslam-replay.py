"""Audit a default full-sequence SplatSLAM run against the RGB index only."""

import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def rigid(pose):
    if len(pose) != 4 or pose[3] != [0, 0, 0, 1]:
        return False
    if not all(math.isfinite(value) for row in pose for value in row):
        return False
    x, y, z = (row[:3] for row in pose[:3])
    cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    return math.dist(cross, z) < 1e-4 and all(abs(math.hypot(*v) - 1) < 1e-4 for v in (x, y, z))


def verify(run, index):
    stamps = [
        float(line.split()[0])
        for line in index.read_text().splitlines()
        if line.partition("#")[0].strip()
    ]
    report = json.loads((run / "metrics.json").read_text())
    require(report["start"] == 0 and report["stride"] == 1, "Expected all input rows")
    require(report["mapping_steps"] > 0 and report["tracking_steps"] > 0, "Invalid update budget")
    rows = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    require(len(rows) == len(stamps) == report["frames"] > 1, "Incomplete RGB sequence")
    count = added = removed = unsupported = 0
    losses = []
    tracking_ms = []
    fixed_camera = report.get("intrinsics_source", "").startswith("UniDepthV2 fixed")
    for i, (stamp, row) in enumerate(zip(stamps, rows)):
        require(row["timestamp"] == stamp and row["index"] == i, f"RGB mismatch at row {i}")
        require(rigid(row["world_from_cv"]), f"Invalid rigid pose at row {i}")
        require(
            all(math.isfinite(x) and x > 0 for x in row["intrinsics"]), f"Invalid camera at {i}"
        )
        if fixed_camera:
            require(row["intrinsics"] == rows[0]["intrinsics"], f"Fixed camera changed at {i}")
        require(row["step"] == 60 + (i + 1) * report["mapping_steps"], f"Update mismatch at {i}")
        require(row["window"] == min(i + 1, report["window"]), f"Replay window mismatch at {i}")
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
            require(
                math.isfinite(row["tracking_initial"])
                and 0 <= row["tracking_loss"] <= row["tracking_initial"]
                and row["tracking_support"] >= 0.025,
                f"Invalid tracking result at {i}",
            )
            losses.append(row["tracking_loss"])
        count += row["added"] - row["removed"]
        added += row["added"]
        removed += row["removed"]
        unsupported += row["unsupported_pruned"]
        require(
            count == row["gaussians"] and 0 < count <= report["max_points"], f"Map mismatch at {i}"
        )
        require(0 <= row["unsupported_pruned"] <= row["removed"], f"Invalid removals at {i}")
    require(
        count == report["gaussians"] and report["steps"] == rows[-1]["step"], "Final map mismatch"
    )
    require(
        math.isclose(median(tracking_ms), report["median_ms"]["tracking"]),
        "Reported median tracking time differs from the trajectory",
    )
    for name in ("map.pt", "last-frame.png", "last-frame-depth.png", "last-frame-depth-m.npy"):
        require((run / name).stat().st_size > 0, f"Missing {name}")
    print(
        json.dumps(
            dict(
                frames=len(rows),
                tracked=len(losses),
                updates=report["steps"],
                gaussians=count,
                added_including_seed=added,
                removed=removed,
                unsupported_pruned=unsupported,
                median_tracking_loss=median(losses),
                worst_tracking_loss=max(losses),
                median_ms=report["median_ms"],
                tracking_p95_ms=(
                    quantiles(tracking_ms, n=100, method="inclusive")[94]
                    if len(tracking_ms) > 1
                    else tracking_ms[0]
                ),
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
    args = parser.parse_args()
    verify(args.run, args.rgb_index)
