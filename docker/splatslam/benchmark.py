"""Measure numerical agreement with UniDepthV2 FP32. No ground truth is loaded."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from stream import WEIGHTS, read_frame, validate_intrinsics


def difference(depth, k, reference, camera):
    validate_intrinsics(k)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Non-finite or nonpositive depth")
    delta = np.abs(depth - reference)
    relative = delta / reference
    shift = np.abs(np.array(k) - camera)
    return dict(
        mae_m=float(delta.mean()),
        abs_rel=float(relative.mean()),
        p95_rel=float(np.percentile(relative, 95)),
        focal_rel=float((shift[:2] / camera[:2]).max()),
        principal_px=float(shift[2:].max()),
    )


def measure(backend, selection, cache):
    # A fresh process for each run releases all CUDA and TensorRT allocations.
    command = [sys.executable, "-u", "predict.py", "--backend", backend, *selection]
    timings, rows = [], []
    peak = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            while (packet := read_frame(process.stdout)) is not None:
                stamp, rgb, depth, _, used, intrinsics, elapsed = packet
                digest = hashlib.sha256(rgb).hexdigest()
                path = cache / f"{len(rows)}.npz"
                if backend == "fp32":
                    np.savez(path, stamp=stamp, digest=digest, depth=depth, k=intrinsics)
                with np.load(path) as ref:
                    if stamp != ref["stamp"] or digest != ref["digest"]:
                        raise ValueError(f"Different RGB input at frame {len(rows)}")
                    rows.append(difference(depth, intrinsics, ref["depth"], ref["k"]))
                timings.append(elapsed)
                peak = max(peak, used)
        finally:
            process.stdout.close()
    if process.returncode or not rows:
        raise RuntimeError(f"{backend} failed, exit {process.returncode}")
    warmup = min(3, len(rows) - 1)
    result = dict(
        frames=len(rows),
        warmup=warmup,
        sampled_device_peak_mib=peak / 2**20,
        median_ms=float(np.median(timings[warmup:])),
        p95_ms=float(np.percentile(timings[warmup:], 95)),
    )
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = dict(
            mean=float(np.mean(values)),
            worst_frame=float(max(values)),
            worst_index=int(np.argmax(values)),
        )
    return result


def main():
    from trt_encoder import GROUPS, PRESETS, PROFILES, TOGGLES

    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe-depth", action="store_true")
    action.add_argument("--benchmark-depth", action="store_true")
    action.add_argument("--probe-trt", action="store_true")
    parser.add_argument("--candidate")
    args, selection = parser.parse_known_args()
    candidates = ["fp32", "pytorch"]
    if args.probe_depth:
        candidates.extend("probe-" + key for key in (*PRESETS, *GROUPS, "patch", "camera", "depth"))
    elif args.probe_trt:
        candidates.extend("trt-" + key for key in ("mixed", *TOGGLES))
    elif args.candidate:
        candidates.append(args.candidate)
    else:
        candidates.extend(
            "trt-" + key
            for key in (*PRESETS, "attention", "mixed-depth", "tuned-base", "tuned", "tuned-graph")
        )
    report = dict(
        weights=WEIGHTS,
        unidepth=os.environ["UNIDEPTH_REVISION"],
        selection=selection,
        gpu=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        torch=version("torch"),
        tensorrt=None if args.probe_depth else version("tensorrt-cu12-bindings"),
        profiles={
            **PROFILES,
            "attention": TOGGLES["without-mlp"],
            "mixed-depth": (*PROFILES["mixed"], "depth_autocast"),
            "tuned-base": (*PROFILES["tuned"], "depth_autocast"),
            "tuned": (*PROFILES["tuned"], "depth_autocast"),
            "tuned-graph": (*PROFILES["tuned"], "depth_autocast", "cuda_graph"),
        },
        failures={},
        results={},
    )
    out = Path(tempfile.mkdtemp(dir="/output", prefix="depth-comparison-")) / "metrics.json"
    print(f"Writing {out}", flush=True)
    with tempfile.TemporaryDirectory(dir="/cache") as tmp:
        for backend in candidates:
            try:
                # Keep cold-builder allocations out of the deployment comparison.
                if args.benchmark_depth and backend.startswith("trt-"):
                    subprocess.run(
                        [sys.executable, "predict.py", "--check", "--backend", backend], check=True
                    )
                result = measure(backend, selection, Path(tmp))
            except (EOFError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                if backend == "fp32":
                    raise
                report["failures"][backend] = str(exc)
                out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(f"{backend} failed: {exc}", file=sys.stderr)
                continue
            if backend != "fp32" and result["frames"] != report["results"]["fp32"]["frames"]:
                raise ValueError("Frame count mismatch")
            report["results"][backend] = result
            out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(
                f"{backend}  {result['median_ms']:.2f} ms  {result['sampled_device_peak_mib']:.0f} MiB  "
                f"depth AbsRel {100 * result['abs_rel']['mean']:.5f}%  "
                f"worst frame {100 * result['abs_rel']['worst_frame']:.5f}%",
                flush=True,
            )
    if report["failures"]:
        raise SystemExit(f"Failed comparisons in {out}: {list(report['failures'])}")


if __name__ == "__main__":
    main()
