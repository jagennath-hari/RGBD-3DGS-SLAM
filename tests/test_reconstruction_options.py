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

    def test_combination_keeps_tracking_budget(self):
        args = self.parse("spatial,fused,register,confidence,overlap,deform", "--revisit")
        self.assertEqual(args.tracking_steps, 60)
        self.assertEqual(args.motion_prior, "orb-xfeat")
        self.assertFalse(self.parse("normalized", backend="sensor").revisit)

    def test_wheel_depth_only_scales_predictions(self):
        wheels = ("--wheels", "wheels.txt")
        self.assertTrue(self.parse("", *wheels, "--wheel-depth").wheel_depth)
        for source in ({"backend": "sensor"}, {"depth_topic": "/camera/depth"}):
            with self.subTest(source=source):
                self.assertFalse(self.parse("", *wheels, **source).wheel_depth)
                with self.assertRaises(SystemExit):
                    self.parse("", *wheels, "--wheel-depth", **source)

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
