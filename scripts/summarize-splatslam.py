"""Print the most useful validation results and distinguish a user stop from a pass."""

import json
import sys
from pathlib import Path


def summarize(run):
    report = run / "evaluation/report.json"
    result = json.loads(report.read_text())
    samples = run.parent / "peak-device-mib.txt"
    # Notebook runs sample GPU memory in the mapping loop only.
    peak = (
        samples.read_text().strip()
        if samples.exists()
        else round(result["sampled_device_peak_mib"])
    )
    interrupted = result.get("interrupted", False)
    status = "Interrupted" if interrupted else "Completed"
    if result.get("evaluation_interrupted"):
        status = "Scoring interrupted"
    if result.get("partial"):
        status += " (partial)"
    frames = result["frames"]
    print(
        f"{status} — {result['sequence']} — {frames}/{result.get('total_frames', frames)} frames mapped"
    )
    print(f"Loop {result['fps']:.2f} FPS | Peak sampled device memory {peak} MiB")
    if regions := result.get("semantics"):
        print(
            f"Regions {regions['regions']} | Assigned {regions['assigned']}/{result['gaussians']} Gaussians"
            f" | Median fusion {regions['median_keyframe_ms']:.1f} ms/keyframe"
        )
    for name, pose in (result["trajectory"] or {}).items():
        print(
            f"{name.capitalize()} RMSE | ATE {100 * pose['ate_m']['rmse']:.2f} cm"
            f" | ARE {pose['are_deg']['rmse']:.2f}°"
        )
    images = result["images"] or {}
    rgb = images.get("mean")
    if images.get("evaluation_interrupted"):
        print(f"Images scored {images['evaluated']}/{images['target']}")
    if rgb:
        print(f"PSNR {rgb['psnr_db']:.2f} dB | SSIM {rgb['ssim']:.4f} | LPIPS {rgb['lpips']:.4f}")
    geometry = result["geometry"]
    if geometry:
        depth = geometry["reference_camera"]
        surface = geometry["surface"]
        if geometry.get("evaluation_interrupted"):
            print(f"Depth pairs scored {geometry['evaluated']}/{geometry['target']}")
        if depth:
            print(f"Reference depth RMSE {100 * depth['rmse_m']:.2f} cm")
        if surface:
            print(
                f"Chamfer L1 {100 * surface['chamfer_l1_m']:.2f} cm"
                f" | F1 at 10 cm {surface['at_10cm']['f_score']:.3f}"
            )
    for metric, reason in result.get("skipped", {}).items():
        print(f"{metric.capitalize()} — {reason}")
    print(f"Report saved to {report}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(summarize(Path(sys.argv[1])))
