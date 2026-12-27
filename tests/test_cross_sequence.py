"""CPU-only checks for complete cross-sequence replay summaries."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

api = runpy.run_path(str(Path(__file__).with_name("compare-splatslam-monogs.py")))
markdown = api["markdown"]


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def pair(self, seq, translation):
        frames, aligned, pairs, duplicates = api["COVERAGE"][seq]
        report = self.root / seq / "evaluation/report.json"
        scores = self.root / seq / "native/scores"
        report.parent.mkdir(parents=True)
        scores.mkdir(parents=True)
        rpe = dict(pairs=aligned - 30, translation_m=dict(rmse=0.025), rotation_deg=dict(rmse=1))
        pose = dict(
            ate_m=dict(rmse=0.2),
            are_deg=dict(rmse=3),
            frames=frames,
            matched=aligned,
            alignment="SE(3)",
            max_gap_s=0.1,
            rpe={"30": rpe},
            duplicate_reference_rows=duplicates,
        )
        common = dict(online=pose, final=pose, frames=frames, gpu="Test GPU")
        image = dict(
            run="native",
            splatslam=None,
            frames=frames,
            evaluated=frames,
            stride=1,
            mean=dict(psnr_db=18, ssim=0.71, lpips=0.423),
        )
        geometry = dict(
            run="native",
            alignment="SE(3)",
            alignment_frames=aligned,
            rgb_frames=frames,
            matched=pairs,
            evaluated=pairs,
            stride=1,
            max_time_delta_ms=9.9,
            voxel_m=0.02,
            grid_pixels=4,
            min_views=3,
            reference_camera=dict(valid_sensor_pixels=300, rmse_m=0.3, coverage=0.93),
            surface=dict(reference_voxels=500, chamfer_l1_m=0.02, at_10cm=dict(f_score=0.75)),
        )
        native = dict(**common, frontend_fps=1.5, peak_device_mib=4000, fixed_poses=False)
        legacy = seq == "fr3-office"
        if not legacy:
            native["sequence"] = geometry["sequence"] = seq
        (scores / "trajectory.json").write_text(json.dumps(native))
        (scores / "images.json").write_text(json.dumps(image))
        ((scores.parent if legacy else scores) / "geometry.json").write_text(json.dumps(geometry))
        splat = dict(
            run="splat",
            sequence=seq,
            profile="splatslam-rgbd",
            frames=frames,
            splatslam="commit",
            gpu="Test GPU",
            fps=4,
            sampled_device_peak_mib=2000,
            trajectory=dict(online=dict(pose, ate_m=dict(rmse=translation)), final=pose),
            images=dict(image, run="splat", splatslam="commit"),
            geometry=dict(geometry, run="splat", sequence=seq),
        )
        report.write_text(json.dumps(splat))
        return report, scores

    def test_legacy_and_macro_mean(self):
        a, b = self.pair("fr3-office", 0.1)
        result = markdown([(a.parent.parent, b.parent), self.pair("fr2-xyz", 0.5)])
        self.assertIn(
            "| ATE (cm) ↓ | 10.00 / 20.00 | 50.00 / 20.00 | 30.00 / 20.00 | 1 / 1 |", result
        )
        self.assertIn("| RPE (mm) ↓ | 25.00 / 25.00 |", result)
        self.assertIn("| 0.4230 / 0.4230 | 0 / 0 |", result)
        self.assertIn("| 4.00 / 1.50 | 2 / 0 |", result)

    def test_all_tum_sequences(self):
        pairs = [self.pair(seq, 0.1) for seq in api["COVERAGE"]]
        result = markdown(pairs)
        self.assertIn("| fr1-desk | fr2-xyz | fr3-office |", result)
        self.assertIn("| 10.00 / 20.00 | 3 / 0 |", result)

    def test_reject_mismatched_inputs(self):
        a, b = self.pair("fr1-desk", 0.2)
        _, c = self.pair("fr2-xyz", 0.3)
        with self.assertRaisesRegex(ValueError, "same supported"):
            markdown([(a, c)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            markdown([(a, b), (a, b)])
        original = a.read_text()
        for field, key, value in [
            ("images", "stride", 2),
            ("images", "evaluated", 610),
            ("geometry", "voxel_m", 0.01),
            ("geometry", "run", "other"),
            ("geometry", "evaluated", 100),
        ]:
            modified = json.loads(original)
            modified[field][key] = value
            a.write_text(json.dumps(modified))
            with self.assertRaises(ValueError):
                markdown([(a, b)])
        a.write_text(original)
        (a.parent.parent / "trajectory.jsonl").write_text('{"timestamp":1}\n')
        (b.parent / "timestamps.json").write_text("[2]")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            markdown([(a, b)])

    def test_reject_interruption_even_on_final_frame(self):
        report, scores = self.pair("fr1-desk", 0.1)
        original = json.loads(report.read_text())
        for frames in (612, 613):
            result = dict(original, interrupted=True, partial=frames < 613, frames=frames)
            report.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "without interruption"):
                markdown([(report, scores)])
        report.write_text(json.dumps(original))
        (report.parent.parent / "metrics.json").write_text('{"interrupted":true}')
        with self.assertRaisesRegex(ValueError, "without interruption"):
            markdown([(report, scores)])

    def test_reject_fixed_or_invalid_poses(self):
        a, b = self.pair("fr2-xyz", 0.3)
        path = b / "trajectory.json"
        native = json.loads(path.read_text())
        path.write_text(json.dumps(dict(native, fixed_poses=True)))
        with self.assertRaisesRegex(ValueError, "standard"):
            markdown([(a, b)])
        for key, value in [("duplicate_reference_rows", 0), ("alignment", "Sim(3)")]:
            path.write_text(json.dumps(dict(native, online=native["online"] | {key: value})))
            with self.assertRaisesRegex(ValueError, "alignment"):
                markdown([(a, b)])
