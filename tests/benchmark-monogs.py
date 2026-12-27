"""Run the pinned MonoGS TUM frontend on RGB only, deferring evaluation to the host."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
import wandb
import yaml

import slam
import utils.slam_frontend as frontend
from utils.camera_utils import Camera
from utils.config_utils import load_config
from utils.dataset import TUMParser

ROOT = Path("/output")
FIXED = os.environ.get("FIXED_POSES") == "1"
SEQUENCE = os.environ["BENCHMARK_SEQUENCE"]


def rgb_index(parser, datapath, frame_rate=-1):
    # Skip the TUM depth/pose association and its 32 Hz subsampling.
    base = Path(datapath)
    rows = parser.parse_list(base / "rgb.txt")
    if any(
        (base / item).exists() for item in ("groundtruth.txt", "pose.txt", "depth.txt", "depth")
    ):
        raise RuntimeError("Reference depth and poses must remain outside the online benchmark")
    assert np.all(np.diff(rows[:, 0].astype(float)) > 0)
    assert all(Path(name).parent == Path("rgb") for name in rows[:, 1])
    parser.color_paths = [str(base / name) for name in rows[:, 1]]
    parser.depth_paths = [
        str(base / "neural_depth" / f"depth_data_{i}.npy") for i in range(len(rows))
    ]
    # MonoGS uses the first entry to set the world origin.
    parser.poses = [np.eye(4, dtype=np.float32) for _ in rows]
    (ROOT / "timestamps.json").write_text(json.dumps(rows[:, 0].astype(float).tolist()))


def pose(camera):
    w2c = np.eye(4)
    w2c[:3, :3] = camera.R.detach().cpu().numpy()
    w2c[:3, 3] = camera.T.detach().cpu().numpy()
    return np.linalg.inv(w2c).tolist()


class Recorder(frontend.FrontEnd):
    def run(self):
        self.telemetry.has_ground_truth = False
        self.online = [np.eye(4).tolist()]
        self.intrinsics = self.dataset.K.tolist()
        print("Estimated intrinsics", self.intrinsics, flush=True)
        start = time.perf_counter()
        super().run()
        torch.cuda.synchronize()
        self.seconds = time.perf_counter() - start

    def tracking(self, index, camera):
        result = super().tracking(index, camera)
        assert index == len(self.online)
        self.online.append(pose(camera))
        return result


def main():
    torch.multiprocessing.set_start_method("spawn")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    TUMParser.load_poses = rgb_index
    # Suppress meaningless online comparisons against identity placeholders.
    frontend.eval_ate = lambda *args, **kwargs: None
    slam.FrontEnd = Recorder
    # Inherit only the standard RGB-D optimizer, with no sequence-specific
    # calibration. The TUM loader replaces the temporary identity K before
    # the first frame reaches SLAM. Depth predictions already use metres.
    config = load_config("configs/rgbd/tum/base_config.yaml")
    config["Dataset"].update(
        dataset_path=str(Path("/data") / os.environ["TUM_SCENE"]),
        intrinsics_calibration_frames=5,
        Calibration=dict(
            width=640,
            height=480,
            fx=1.0,
            fy=1.0,
            cx=0.0,
            cy=0.0,
            distorted=False,
            k1=0.0,
            k2=0.0,
            k3=0.0,
            p1=0.0,
            p2=0.0,
            depth_scale=1.0,
        ),
    )
    config["Telemetry"] = yaml.safe_load(Path("/config/tum.yaml").read_text())["Telemetry"]
    config["Results"].update(
        save_dir=str(ROOT),
        save_trj=False,
        use_gui=False,
        use_wandb=False,
        save_results=True,
        eval_rendering=False,
    )
    config["gui_override"] = True
    if FIXED:
        config["Training"]["pose_window"] = 0
        original = Camera.init_from_dataset

        def fixed_camera(*args, **kwargs):
            camera = original(*args, **kwargs)
            camera.exposure_a.requires_grad_(False)
            camera.exposure_b.requires_grad_(False)
            return camera

        Camera.init_from_dataset = staticmethod(fixed_camera)
    (ROOT / "config.yml").write_text(yaml.safe_dump(config))
    wandb.init(mode="disabled")
    rclpy.init()
    start = time.perf_counter()
    system = slam.SLAM(config, save_dir=str(ROOT))
    elapsed = time.perf_counter() - start
    runner = system.frontend
    n = len(runner.cameras)
    assert len(runner.online) == n == len(system.dataset) == len(system.dataset._depth_ready)
    assert not system.dataset.disorted and not np.allclose(system.dataset.K, np.eye(3))
    final = [pose(runner.cameras[i]) for i in range(n)]
    report = dict(
        frames=n,
        sequence=SEQUENCE,
        intrinsics_source="UniDepthV2 fixed from first five RGB frames",
        depth_source="UniDepthV2",
        telemetry=config["Telemetry"]["enabled"],
        intrinsics=runner.intrinsics,
        keyframes=runner.kf_indices,
        fixed_poses=FIXED,
        frontend_seconds=runner.seconds,
        elapsed_seconds=elapsed,
        gpu=torch.cuda.get_device_name(),
        gaussians=len(runner.gaussians.get_xyz),
        online=runner.online,
        final=final,
    )
    (ROOT / "estimates.json").write_text(json.dumps(report, allow_nan=False))
    print("Saved", n, "poses and", len(runner.kf_indices), "keyframes")
    wandb.finish()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
