"""Check timestamp association and pose separation in the offline comparison."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

compare = runpy.run_path(str(Path(__file__).with_name("compare-monogs-keyframes.py")))["compare"]


class KeyframeTest(unittest.TestCase):
    def test_association_and_estimate_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "plot").mkdir()
            # The second RGB timestamp is too close to the first for MonoGS.
            times = [0.0, 0.01, 0.04, 0.08, 0.12]
            points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]]
            truth = np.repeat(np.eye(4)[None], len(times), axis=0)
            truth[:, :3, 3] = points
            for kind in ("rgb", "depth"):
                (root / f"{kind}.txt").write_text("".join(f"{t} {kind}/x.png\n" for t in times))
            with (root / "groundtruth.txt").open("w") as stream:
                for t, p in zip(times, points):
                    print(t, *p, 0, 0, 0, 1, file=stream)
            selected = [0, 2, 3, 4]
            estimated = truth[selected].copy()
            estimated[:, 0, 3] += 2
            data = dict(
                trj_id=[0, 1, 2, 3], trj_est=estimated.tolist(), trj_gt=truth[selected].tolist()
            )
            target = root / "plot/trj_final.json"
            target.write_text(json.dumps(data))
            run = root / "candidate"
            run.mkdir()
            (run / "metrics.json").write_text(json.dumps(dict(frames=len(times))))
            with (run / "trajectory.jsonl").open("w") as stream:
                for i, t in enumerate(times):
                    row = dict(index=i, timestamp=t, world_from_cv=truth[i].tolist())
                    print(json.dumps(row), file=stream)
            manifest = root / "keyframes.json"
            result = compare(root, root, [run], manifest)
            self.assertEqual(result["matched"], 4)
            for report in result["results"].values():
                self.assertAlmostEqual(report["ate_m"]["rmse"], 0)
            self.assertEqual(
                json.loads(manifest.read_text()),
                dict(rgb_indices=selected, monogs_poses=estimated.tolist()),
            )
            data["trj_gt"][2][0][3] = 4
            target.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "trj_gt"):
                compare(root, root, [run])


if __name__ == "__main__":
    unittest.main()
