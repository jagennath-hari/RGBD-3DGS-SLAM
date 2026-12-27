"""Exercise the real Bash pipelines and terminal Ctrl+C without Docker, network or GPU."""

import os
import pty
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stub(path, script):
    path.write_text("#!/bin/bash\nset -eu\n" + script)
    path.chmod(0o755)


def checkout(root):
    (root / "scripts").mkdir()
    (root / "tests").mkdir()
    (root / "config").mkdir()
    shutil.copy(ROOT / "run.sh", root)
    for name in (
        "start-splatslam.sh",
        "validate-splatslam.sh",
        "evaluate-splatslam.sh",
        "docker-common.sh",
        "summarize-splatslam.py",
    ):
        shutil.copy(ROOT / "scripts" / name, root / "scripts")
    shutil.copy(ROOT / "config/docker.env", root / "config")
    stub(root / "id", "echo 1000")
    stub(
        root / "git",
        """
if [[ $1 == submodule ]]; then
    [[ "$*" == 'submodule update --init -- SplatSLAM UniDepth' ]]
    mkdir -p SplatSLAM/gaussian_splatting_slam UniDepth
    touch SplatSLAM/gaussian_splatting_slam/online.py UniDepth/hubconf.py
else
    echo abc123
fi
""",
    )
    stub(
        root / "curl",
        """
[[ ${!#} == */freiburg1/rgbd_dataset_freiburg1_desk.tgz ]]
while [[ $1 != --output ]]; do shift; done
scene=rgbd_dataset_freiburg1_desk
mkdir -p "$scene/rgb"
echo index > "$scene/rgb.txt"
tar czf "$2" "$scene"
""",
    )
    stub(
        root / "nvidia-smi",
        """
if [[ "$*" == *--query-gpu=compute_cap* ]]; then echo 8.6; exit 0; fi
echo 'time, memory, utilization'
echo '1, 2345, 65'
if [[ "$*" == *-lms* ]]; then exec sleep 30; fi
""",
    )
    stub(
        root / "docker",
        """
case "$1" in
    info|buildx) exit 0 ;;
    build)
        if [[ -t 2 ]]; then echo tty >> progress; else echo plain >> progress; fi
        echo "$*" >> builds
        if [[ "$*" == *--target* ]]; then echo sha256:depth; else echo sha256:mapper; fi > "$3"
        exit 0 ;;
    image) [[ "$*" == "image inspect sha256:mapper" ]]; exit 0 ;;
    run) ;;
    *) exit 1 ;;
esac
case "$*" in
    *experiment.py*|*evaluate.py*) [[ "$*" == *sha256:mapper* ]] ;;
    *) [[ "$*" == *sha256:depth* ]] ;;
esac
case "$*" in
    *--check*) echo 'check diagnostic' >&2; exit 0 ;;
    *evaluate.py*)
        for arg in "$@"; do
            if [[ $arg == *:/evaluation ]]; then dest=${arg%:/evaluation}; fi
        done
        cat > "$dest/report.json" <<'JSON'
{"sequence":"fr1-desk","frames":1,"total_frames":613,"partial":true,"interrupted":true,
 "fps":1.5,"images":{"mean":{"psnr_db":23,"ssim":0.8,"lpips":0.2}},
 "trajectory":null,"geometry":null,"skipped":{"trajectory":"Too few poses"}}
JSON
        ;;
    */observer.py*) while [[ ! -f published ]]; do sleep .02; done; echo received ;;
    *ros_output.py*) grep -qx saved; touch published ;;
    *experiment.py*)
        [[ "$*" == *SPLATSLAM_VALIDATION=1* && "$*" == *device=0* ]]
        [[ "$*" == *"--profile splatslam-rgbd"* ]]
        echo 'mapping diagnostic' >&2
        for arg in "$@"; do
            if [[ $arg == *:/output ]]; then run=${arg%:/output}/fr1-desk-online-test; fi
        done
        read -r frame
        [[ $frame == frame ]]
        touch mapping
        read -r end
        [[ $end == interrupted ]]
        mkdir "$run"
        echo '{"sequence":"fr1-desk"}' > "$run/metrics.json"
        echo map > "$run/map.pt"
        echo '{}' > "$run/trajectory.jsonl"
        echo saved ;;
    *)
        [[ "$*" == *trt-tuned-graph* ]]
        trap 'echo interrupted; exit 0' INT
        echo frame
        while true; do sleep .05; done ;;
esac
""",
    )
    (root / "tests/verify-splatslam-replay.py").write_text("""
import sys, pathlib
if '--ros-receipts' in sys.argv:
    assert pathlib.Path(sys.argv[-1]).read_text().strip() == 'received'
print('{}')
""")


class ValidationLauncher(unittest.TestCase):
    def test_terminal_interrupt(self):
        master, terminal = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)
        for options in ([], ["--fresh-build", "--sequence", "fr1-desk", "--no-ros"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                checkout(root)
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
                env.pop("TORCH_CUDA_ARCH_LIST", None)
                if options:
                    env["TORCH_CUDA_ARCH_LIST"] = "8.0;8.9"
                process = subprocess.Popen(
                    ["./run.sh", *options],
                    cwd=root,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT if options else terminal,
                    text=True,
                    start_new_session=True,
                )
                try:
                    deadline = time.monotonic() + 8
                    while not (root / "mapping").exists() and process.poll() is None:
                        if time.monotonic() >= deadline:
                            self.fail("Mock pipeline did not start")
                        time.sleep(0.02)
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    log, _ = process.communicate(timeout=8)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.communicate(timeout=5)
                self.assertEqual(process.returncode, 130, log)
                progress = "plain" if options else "tty"
                self.assertEqual((root / "progress").read_text().splitlines(), [progress] * 2)
                self.assertEqual((root / "published").exists(), not options)
                bundle = next((root / "output/validation").iterdir())
                self.assertIn("check diagnostic", (bundle / "check.log").read_text())
                self.assertIn("mapping diagnostic", (bundle / "replay.log").read_text())
                self.assertEqual((bundle / "audit.json").read_text().strip(), "{}")
                self.assertNotIn("{}", log)
                builds = (root / "builds").read_text().splitlines()
                self.assertEqual(["--pull --no-cache" in b for b in builds], [bool(options)] * 2)
                arch = env.get("TORCH_CUDA_ARCH_LIST", "8.6")
                self.assertIn(f"TORCH_CUDA_ARCH_LIST={arch} ", builds[1])
                for expected in (
                    "Interrupted (partial)",
                    "1/613 frames",
                    "2345 MiB",
                    "PSNR 23.00",
                    "Skipped trajectory",
                    "Report saved",
                ):
                    self.assertIn(expected, log)
