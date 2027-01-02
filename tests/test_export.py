"""Portable exports, offline mount isolation, and no-overwrite checks without Docker."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from evaluation import export

launcher = Path(__file__).resolve().parents[1] / "scripts/evaluate-splatslam.sh"


class ExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_ply_raw_channels_and_rotation(self):
        model = dict(
            means=np.array([[1, 2, 3]]),
            features_dc=np.array([[4, 5, 6]]),
            features_rest=np.arange(9).reshape(1, 3, 3),
            opacities=np.array([[-3]]),
            scales=np.array([[-4, -5, -6]]),
            quats=np.array([[0, 2, 0, 0]]),
        )
        path = self.root / "map.ply"
        export.write_ply(path, model)
        header, binary = path.read_bytes().split(b"end_header\n")
        self.assertIn(b"element vertex 1\n", header)
        self.assertIn(b"property float f_rest_8\nproperty float opacity", header)
        np.testing.assert_equal(
            np.frombuffer(binary, dtype="<f4"),
            [1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 3, 6, 1, 4, 7, 2, 5, 8, -3, -4, -5, -6, 0, 1, 0, 0],
        )
        for invalid in (np.nan, 0):
            model["quats"] = np.full((1, 4), invalid)
            with self.assertRaises(ValueError):
                export.write_ply(path, model)

    def test_tum_pose_world_from_camera_and_xyzw(self):
        path = self.root / "poses.txt"
        pose = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]])
        export.write_tum(path, [123.4], pose[None])
        np.testing.assert_allclose(
            np.loadtxt(path), [123.4, 2, 3, 4, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]
        )

    def test_report_preserves_seed_and_wheel_depth_setting(self):
        with (
            patch.dict("sys.modules", torch=MagicMock()),
            patch.object(export, "plot"),
            patch.object(export.images, "evaluate", return_value={}),
        ):
            for setting in ({"wheel_depth": True}, {"wheel_depth": False}, {}):
                with self.subTest(setting=setting):
                    metrics = dict(
                        frames=1, mapping_seconds=1.0, wheel_odometry=True, seed=0, **setting
                    )
                    export.evaluate(self.root, self.root, self.root, metrics, {}, 1)
                    report = json.loads((self.root / "report.json").read_text())
                    self.assertEqual(report["seed"], 0)
                    if setting:
                        self.assertIs(report["wheel_depth"], setting["wheel_depth"])
                    else:
                        self.assertNotIn("wheel_depth", report)

    def test_publish_refuses_collisions_before_writing(self):
        stage = self.root / "stage"
        stage.mkdir()
        (stage / "a").write_text("new")
        (stage / "b").write_text("match")
        previous = self.root / "b"
        previous.write_text("original")
        publish = export.publish
        with self.assertRaises(FileExistsError):
            publish(stage, self.root)
        self.assertEqual(previous.read_text(), "original")
        self.assertFalse((self.root / "a").exists())
        previous.write_text("match")
        publish(stage, self.root)
        self.assertEqual((self.root / "a").read_text(), "new")
        (self.root / "a").unlink()
        (self.root / "a").symlink_to(stage / "a")
        with self.assertRaises(FileExistsError):
            publish(stage, self.root)

    def test_launcher_mounts_and_dataset_selection(self):
        docker = self.root / "docker"
        docker.write_text('#!/bin/sh\nif [ "$1" = run ]; then printf "%s\\n" "$@"; fi\n')
        docker.chmod(0o755)
        run = self.root / "run"
        run.mkdir()
        for name in ("map.pt", "trajectory.jsonl"):
            (run / name).write_text("data")
        cache = self.root / "cache"
        cache.mkdir()
        data = self.root / "datasets"

        def invoke(action, *extra, success=True):
            result = subprocess.run(
                [launcher, action, run, "--cache", cache, "--data", data, *extra],
                env={**os.environ, "PATH": str(self.root) + os.pathsep + os.environ["PATH"]},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode == 0, success, result.stderr)
            return result.stdout.splitlines()

        for sequence, folder in [
            ("fr1-desk", "freiburg1_desk"),
            ("fr1-desk2", "freiburg1_desk2"),
            ("fr1-room", "freiburg1_room"),
            ("fr2-desk", "freiburg2_desk"),
            ("fr2-xyz", "freiburg2_xyz"),
            ("fr3-office", "freiburg3_long_office_household"),
            ("custom", "example"),
        ]:
            dataset = data / ("rgbd_dataset_" + folder)
            (dataset / "rgb").mkdir(parents=True)
            (dataset / "depth").mkdir()
            for name in ("rgb.txt", "depth.txt", "groundtruth.txt"):
                (dataset / name).write_text("data")
            (run / "metrics.json").write_text(json.dumps({"sequence": sequence}))
            extra = ["--sequence-dir", dataset] if sequence == "custom" else []
            args = invoke("all", *extra)
            self.assertIn("evaluation.export", args)
            self.assertIn(f"{launcher.parents[1]}/evaluation:/opt/experiment/evaluation:ro", args)
            self.assertIn(f"{run}:/results/run:ro", args)
            self.assertIn(f"{dataset}/rgb:/data/rgb:ro", args)
            self.assertIn(f"{dataset}/groundtruth.txt:/data/groundtruth.txt:ro", args)
            self.assertEqual(f"{dataset}/depth:/data/depth:ro" in args, sequence != "custom")
            self.assertFalse(any(":/data/" in a and not a.endswith(":ro") for a in args))
            self.assertIn(f"{run}/evaluation:/evaluation", args)
            invoke("all", *extra, "--output", dataset, success=False)
        args = invoke("export")
        self.assertNotIn("--gpus", args)
        self.assertFalse(any(":/data" in a for a in args))
        for path in (self.root, run):
            invoke("export", "--output", path, success=False)
