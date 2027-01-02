import io
import os
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from src.mapper.options import parse_args


class ReconstructionOptions(unittest.TestCase):
    def parse(self, modes, *extra, backend="foundationgeo-trt", depth_topic=""):
        env = dict(SPLAT_EXPERIMENTS=modes, DEPTH_BACKEND=backend, FIXED_CAMERA="1")
        env["SPLATSLAM_DEPTH_TOPIC"] = depth_topic
        with patch.dict(os.environ, env, clear=True), redirect_stderr(io.StringIO()):
            return parse_args(
                [
                    "--profile",
                    "splatslam-rgbd",
                    "--seed-spacing",
                    "8",
                    "--exposure",
                    "--local-ba",
                    "--adaptive-seeds",
                    "--densify",
                    "--raster-overlap",
                    "--scheduled-pruning",
                    "--near-plane",
                    "0.2",
                    "--stable-projection",
                    *extra,
                ]
            )

    def test_mapper_seed(self):
        with patch.dict(os.environ, clear=True), redirect_stderr(io.StringIO()):
            self.assertEqual(parse_args([]).seed, 42)
            for seed in (0, 41, 43, 2**32 - 1):
                os.environ["SPLAT_SEED"] = str(seed)
                self.assertEqual(parse_args([]).seed, seed)
            for invalid in ("", "-1", "42.0", "seed", str(2**32)):
                os.environ["SPLAT_SEED"] = invalid
                with self.subTest(seed=invalid), self.assertRaises(SystemExit):
                    parse_args([])

    def test_combination_keeps_tracking_budget(self):
        args = self.parse("spatial,fused,register,confidence,overlap,deform", "--revisit")
        self.assertEqual(args.tracking_steps, 60)
        self.assertEqual(args.motion_prior, "orb-xfeat")
        self.assertFalse(self.parse("normalized", backend="sensor").revisit)

    def test_mapping_experiments_preserve_tracking_and_require_region_inputs(self):
        mapping = "inverse-seeds,color-refine,subtiles"
        self.assertFalse(self.parse(mapping, backend="sensor").semantics)
        for name in ("footprint-ids", "region-confidence"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.parse(name)
            self.assertTrue(self.parse(name, "--semantics").semantics)
        args = self.parse(
            mapping + ",region-tracks,footprint-ids,region-confidence,validate-xfeat",
            "--semantics",
            "--splat-graph",
        )
        self.assertEqual(args.motion_prior, "orb-xfeat")
        self.assertEqual(args.tracking_steps, 60)
        self.assertTrue(args.splat_graph)

    def test_correction_validation_requires_the_incremental_graph(self):
        for name in ("validate-graph", "validate-loops", "validate-xfeat", "validate-fusion"):
            with self.assertRaises(SystemExit):
                self.parse(name, "--revisit")
            self.assertTrue(self.parse(name, "--splat-graph").splat_graph)
        with self.assertRaises(SystemExit):
            self.parse("validate-graph,validate-loops", "--splat-graph")
        with self.assertRaises(SystemExit):
            self.parse("validate-xfeat,validate-fusion", "--splat-graph")

    def test_geometry_refinement(self):
        geometry = "tangent-split,geometry-lock,surface-retention,ray-distortion"
        self.parse(geometry, backend="sensor")
        with self.assertRaises(SystemExit):
            self.parse(geometry + ",normal")
        modes = geometry + ",triangulated-depth,landmark-graph,validate-xfeat"
        self.assertEqual(self.parse(modes, "--splat-graph").tracking_steps, 60)
        self.parse(modes, "--splat-graph", "--wheels", "w.txt", "--wheel-fusion", "joint")
        for flag in ("triangulated-depth", "landmark-graph"):
            with self.assertRaises(SystemExit):
                self.parse(flag, "--revisit")
            with self.assertRaises(SystemExit):
                self.parse(flag, "--splat-graph", backend="sensor")
            for other in ("jointdepth", "spatial", "multiview"):
                with self.assertRaises(SystemExit):
                    self.parse(f"{flag},{other}", "--splat-graph")

    def test_rgbd_appearance_and_density_modes(self):
        modes = "absgrad,ssim-loss,residual-seeds,structure-split,mip-floor,adaptive-views"
        for incompatible in ("ray", "dual"):
            with self.subTest(mode=incompatible), self.assertRaises(SystemExit):
                self.parse(f"residual-seeds,{incompatible}")
        for solve in ("color-ls", "selective-sh", "quadratic-sh"):
            args = self.parse(f"{modes},{solve}", backend="sensor")
            self.assertTrue(args.rgbd_preset)
            self.assertEqual(args.tracking_steps, 60)
            self.assertEqual(args.mapping_steps, 1)
            self.assertEqual(args.keyframe_steps, 10)
            for incompatible in ("ray", "dual", "color-refine"):
                with self.subTest(mode=incompatible), self.assertRaises(SystemExit):
                    self.parse(f"{solve},{incompatible}")

    def test_online_detail_retains_tracking_and_rejects_ambiguous_color_models(self):
        modes = (
            "persistent-stats,reserve-growth,protect-children,frequency-split,"
            "contrast-children,adaptive-sh,spatial-texture,brush-split"
        )
        self.assertEqual(self.parse(modes).tracking_steps, 60)
        for other in ("selective-sh", "quadratic-sh", "color-refine", "dual", "ray"):
            with self.subTest(other=other), self.assertRaises(SystemExit):
                self.parse(f"{modes},{other}")

    def test_detail_experiments_are_independent_of_tracking(self):
        args = self.parse("brush-split,quadratic-sh,absgrad,detail-budget", "--splat-graph")
        self.assertEqual(args.tracking_steps, 60)
        self.assertEqual(args.motion_prior, "orb-xfeat")
        for pair in ("brush-split,structure-split", "selective-sh,quadratic-sh"):
            with self.subTest(pair=pair), self.assertRaises(SystemExit):
                self.parse(pair)

    def test_wheel_depth_only_scales_predictions(self):
        wheels = ("--wheels", "wheels.txt")
        self.assertTrue(self.parse("", *wheels, "--wheel-depth").wheel_depth)
        for source in ({"backend": "sensor"}, {"depth_topic": "/camera/depth"}):
            with self.subTest(source=source):
                self.assertFalse(self.parse("", *wheels, **source).wheel_depth)
                with self.assertRaises(SystemExit):
                    self.parse("", *wheels, "--wheel-depth", **source)

    def test_joint_wheel_fusion_implies_depth_only_in_joint_mode(self):
        wheels = ("--wheels", "wheels.txt")
        default = self.parse("", *wheels)
        self.assertEqual(default.wheel_fusion, "graph")
        self.assertFalse(default.wheel_depth)
        for flags in ((), ("--wheel-depth",)):
            args = self.parse("landmarks", *wheels, "--wheel-fusion", "joint", *flags)
            self.assertEqual(args.wheel_fusion, "joint")
            self.assertTrue(args.wheel_depth)
            self.assertEqual(args.motion_prior, "orb-xfeat")

    def test_accelerometer_requires_joint_wheels(self):
        wheels = ("--wheels", "wheels.txt")
        joint = (*wheels, "--wheel-fusion", "joint")
        accel = ("--accelerometer", "accelerometer.txt")
        self.assertIsNone(self.parse("", *joint).accelerometer)
        args = self.parse("", *joint, *accel)
        self.assertEqual(args.accelerometer, "accelerometer.txt")
        self.assertTrue(args.wheel_depth)
        for flags in ((), wheels, (*wheels, "--wheel-fusion", "filter")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.parse("", *flags, *accel)

    def test_tilt_requires_joint_wheels_with_or_without_accelerometer(self):
        wheels = ("--wheels", "wheels.txt")
        joint = (*wheels, "--wheel-fusion", "joint")
        self.assertIsNone(self.parse("", *joint).wheel_tilt)
        for optional in ((), ("--accelerometer", "accel.txt")):
            args = self.parse("", *joint, "--wheel-tilt", "auto", *optional)
            self.assertEqual(args.wheel_tilt, "auto")
        for flags in ((), wheels, (*wheels, "--wheel-fusion", "graph")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.parse("", *flags, "--wheel-tilt", "auto")
        with self.assertRaises(SystemExit):
            self.parse("", *joint, "--wheel-tilt", "invalid")

    def test_splat_graph_enables_revisits(self):
        self.assertTrue(self.parse("", "--splat-graph").revisit)
        self.assertFalse(self.parse("", "--revisit").splat_graph)
        wheels = ("--wheels", "wheels.txt")
        for flag in ("--splat-graph", "--revisit"):
            args = self.parse("", *wheels, "--wheel-fusion", "joint", flag)
            self.assertTrue(args.revisit and args.splat_graph and args.wheel_depth)
        with self.assertRaises(SystemExit):
            self.parse("", *wheels, "--splat-graph")

    def test_joint_wheel_fusion_requires_compatible_replay(self):
        joint = ("--wheel-fusion", "joint")
        with self.assertRaises(SystemExit):
            self.parse("", *joint)
        options = (*joint, "--wheels", "wheels.txt")
        for flags in (
            ("--motion-prior", "orb-pnp"),
            ("--profile", "splatslam-window", "--motion-prior", "orb-xfeat"),
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.parse("", *options, *flags)
        for experiment in ("multiview", "spatial", "jointdepth"):
            with self.subTest(experiment=experiment), self.assertRaises(SystemExit):
                self.parse(experiment, *options)
        for source in ({"backend": "sensor"}, {"depth_topic": "/camera/depth"}):
            with self.subTest(source=source), self.assertRaises(SystemExit):
                self.parse("", *options, **source)

    def test_surface_policy_dependencies(self):
        self.parse("landmarks,transmit,pnp-guard,region-tracks", "--semantics")
        with self.assertRaises(SystemExit):
            self.parse("pnp-guard", "--motion-prior", "last")
        with self.assertRaises(SystemExit):
            self.parse("region-tracks")
        args = self.parse("viewcolor,ray,normal,uncertain,jointdepth,transmit,dual")
        self.assertTrue(args.local_ba)
        self.parse("landmarks", backend="sensor")
        for mode in ("uncertain,fused", "jointdepth"):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.parse(mode, backend="sensor")
        with self.assertRaises(SystemExit):
            self.parse("landmarks", "--motion-prior", "last")

    def test_reject_incomplete_experiments(self):
        with self.assertRaises(SystemExit):
            self.parse("anchors")
        for name in ("register", "confidence", "overlap", "spatial,deform"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.parse(name)
        with self.assertRaises(SystemExit):
            self.parse("deform", "--revisit")
        with self.assertRaises(SystemExit):
            self.parse("spatial", "--motion-prior", "last")
        with self.assertRaises(SystemExit):
            self.parse("multiview", backend="sensor")
