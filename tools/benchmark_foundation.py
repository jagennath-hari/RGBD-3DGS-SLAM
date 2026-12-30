"""Compare FoundationGeo camera backends on identical RGB frames, one process per backend."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


DECODERS = {
    "foundationgeo": "reference",
    "encoder-only": "reference",
    "fused-cuda": "cuda",
    "foundationgeo-trt": "trt",
}


def compare(folder, baseline="foundationgeo", candidate="foundationgeo-trt"):
    with np.load(folder / (baseline + ".npz")) as a, np.load(folder / (candidate + ".npz")) as b:
        if not np.array_equal(a["stamps"], b["stamps"]) or not np.array_equal(a["K"], b["K"]):
            raise ValueError("Different frames or calibration")
        x, y = a["depth"], b["depth"]
        first, second = [run["features"].astype(np.float32) for run in (a, b)]
    if x.shape != y.shape or first.shape != second.shape:
        raise ValueError("Different depth or feature dimensions")
    if (
        not all(np.isfinite(t).all() for t in (x, y, first, second))
        or (x < 0).any()
        or (y < 0).any()
    ):
        raise ValueError("Invalid depth or features")
    valid = (x > 0) & (y > 0)
    if not valid.any():
        raise ValueError("No shared depth pixels")
    delta = np.abs(x[valid] - y[valid])
    norm = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    cosine = np.sum(first * second, axis=-1) / np.maximum(norm, 1e-8)
    return dict(
        baseline=baseline,
        candidate=candidate,
        frames=len(x),
        depth_mae_m=float(delta.mean()),
        depth_p95_m=float(np.percentile(delta, 95)),
        depth_abs_rel=float((delta / x[valid]).mean()),
        mask_disagreement=float(np.mean((x > 0) != (y > 0))),
        feature_cosine=float(cosine.mean()),
        feature_max_error=float(np.max(np.abs(first - second))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=[*DECODERS, "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intrinsics", default="517.3,516.5,318.6,255.3")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--stride", type=int, default=17)
    parser.add_argument("--baseline", choices=DECODERS, default="foundationgeo")
    parser.add_argument("--candidate", choices=DECODERS, default="foundationgeo-trt")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.backend == "compare":
        result = compare(args.out, args.baseline, args.candidate)
    else:
        import torch
        from geometry_camera import GeometryCamera
        from predict import calibration, images

        torch.cuda.set_stream(torch.cuda.Stream())
        args.start, args.check = 0, False
        fx, fy, cx, cy = calibration(args.intrinsics)
        k = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], device="cuda")
        backend = "foundationgeo" if args.backend == "foundationgeo" else "foundationgeo-trt"
        model = GeometryCamera(backend, True, decoder=DECODERS[args.backend])
        stamps, elapsed, depths, features = [], [], [], []
        for stamp, rgb in images(args):
            image = torch.from_numpy(rgb).permute(2, 0, 1)
            if not stamps:
                for _ in range(5):
                    model.infer(image, camera=k)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            out = model.infer(image, camera=k)
            depths.append(out["depth"][0, 0].cpu().numpy())
            features.append(out["features"].cpu().numpy())
            elapsed.append((time.perf_counter() - begin) * 1000)
            stamps.append(stamp)
            del out
            if len(stamps) == args.frames:
                break
        if len(stamps) != args.frames:
            raise ValueError("Insufficient RGB frames")
        free, total = torch.cuda.mem_get_info()
        result = dict(
            frames=len(stamps),
            decoder=model.decoder,
            solver_fallbacks=model.graph.fallbacks if model.graph else 0,
            median_ms=float(np.median(elapsed)),
            p95_ms=float(np.percentile(elapsed, 95)),
            torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device_used_mib=(total - free) / 2**20,
        )
        np.savez(
            args.out / (args.backend + ".npz"),
            stamps=stamps,
            K=k.cpu().numpy(),
            depth=depths,
            features=features,
        )
    print(result)
    label = args.backend
    if label == "compare" and (args.baseline, args.candidate) != (
        "foundationgeo",
        "foundationgeo-trt",
    ):
        label = f"compare-{args.baseline}-{args.candidate}"
    (args.out / (label + ".json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
