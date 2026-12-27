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
        "start-splatslam-viewer.sh",
        "splatslam-viewer-common.sh",
        "validate-splatslam.sh",
        "evaluate-splatslam.sh",
        "docker-common.sh",
        "summarize-splatslam.py",
    ):
        shutil.copy(ROOT / "scripts" / name, root / "scripts")
    shutil.copy(ROOT / "config/docker.env", root / "config")
    stub(root / "id", "echo 1000")
    stub(
        root / "xauth",
        """
if [[ $1 == nlist ]]; then echo fake-cookie; else cat > "$2"; fi
""",
    )
    stub(
        root / "git",
        """
if [[ $1 == -C && $3 == config ]]; then
    [[ $4 == --local && $5 == --get && $6 == splatslam.builder ]]
    [[ -f test-builder ]] || exit 1
    cat test-builder
elif [[ $1 == submodule ]]; then
    if [[ ${!#} == PlotJuggler ]]; then
        mkdir -p PlotJuggler
        touch PlotJuggler/versions.env
        exit 0
    fi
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
echo '1 0 0 0 0 0 0 1' > "$scene/groundtruth.txt"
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
        echo "${BUILDX_BUILDER:-default}" >> builders
        if [[ "$*" == *"--target splatslam-viewer"* ]]; then
            echo sha256:viewer > "$3"
            exit 0
        fi
        if [[ -t 2 ]]; then echo tty >> progress; else echo plain >> progress; fi
        echo "$*" >> builds
        if [[ "$*" == *--target* ]]; then echo sha256:depth; else echo sha256:mapper; fi > "$3"
        exit 0 ;;
    image) [[ "$*" == "image inspect sha256:mapper" ]]; exit 0 ;;
    run) ;;
    *) exit 1 ;;
esac
case "$*" in
    *sha256:viewer*)
        for arg in "$@"; do
            if [[ $arg == *:/tmp/viewer.Xauthority:ro ]]; then echo "${arg%%:*}" > opened; fi
        done
        echo 'pj.graphics: "scene2dMediaViewer"'
        while [[ ! -f close-viewer && -f opened && $SECONDS -lt 15 ]]; do sleep .02; done
        touch closed ;;
    *experiment.py*|*evaluate.py*) [[ "$*" == *sha256:mapper* ]] ;;
    *) [[ "$*" == *sha256:depth* ]] ;;
esac
case "$*" in
    *--check*) [[ "$*" != *experiment.py* ]]; echo 'check diagnostic' >&2; exit 0 ;;
    *evaluate.py*)
        for arg in "$@"; do
            if [[ $arg == *:/evaluation ]]; then dest=${arg%:/evaluation}; fi
        done
        stopped=true
        total=613
        if [[ -f complete ]]; then stopped=false; total=1; fi
        cat > "$dest/report.json" <<JSON
{"sequence":"fr1-desk","frames":1,"total_frames":$total,"partial":$stopped,"interrupted":$stopped,
 "fps":1.5,"images":{"mean":{"psnr_db":23,"ssim":0.8,"lpips":0.2}},
 "trajectory":null,"geometry":null,"skipped":{"trajectory":"Too few poses"}}
JSON
        ;;
    */observer.py*) while [[ ! -f published ]]; do sleep .02; done; echo received ;;
    *ros_output.py*)
        [[ "$*" == *"/groundtruth.txt:/reference/groundtruth.txt:ro"* ]]
        grep -qx saved
        touch published ;;
    *experiment.py*)
        [[ "$*" != *groundtruth* ]]
        [[ "$*" == *SPLATSLAM_VALIDATION=1* && "$*" == *device=0* ]]
        [[ "$*" == *SPLATSLAM_TOTAL_FRAMES=1* ]]
        if [[ -n "$DISPLAY" && -d /tmp/.X11-unix ]]; then [[ -f opened ]]; fi
        [[ "$*" == *"--profile splatslam-rgbd"* ]]
        echo 'mapping diagnostic' >&2
        echo 'Mapping 1/1 RGB frames' >&2
        for arg in "$@"; do
            if [[ $arg == *:/output ]]; then run=${arg%:/output}/fr1-desk-online-test; fi
        done
        read -r frame
        [[ $frame == frame ]]
        touch mapping
        read -r end
        [[ $end == interrupted || $end == complete ]]
        mkdir "$run"
        echo '{"sequence":"fr1-desk"}' > "$run/metrics.json"
        echo map > "$run/map.pt"
        echo '{}' > "$run/trajectory.jsonl"
        echo saved ;;
    *)
        [[ "$*" != *groundtruth* ]]
        [[ "$*" == *trt-tuned-graph* ]]
        trap 'echo interrupted; exit 0' INT
        echo frame
        if [[ -f complete ]]; then echo complete; exit 0; fi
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
    def test_report_and_viewer_lifetime(self):
        master, terminal = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)
        headless = ["--fresh-build", "--sequence", "fr1-desk", "--no-ros"]
        for options, interrupt in (([], False), ([], True), (headless, True)):
            with (
                self.subTest(options=options, interrupt=interrupt),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                checkout(root)
                expect_viewer = not options and Path("/tmp/.X11-unix").is_dir()
                if not interrupt:
                    (root / "complete").touch()
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
                env.pop("BUILDX_BUILDER", None)
                if interrupt:
                    (root / "test-builder").write_text("isolated")
                if options:
                    env["BUILDX_BUILDER"] = "explicit"
                env["DISPLAY"] = "" if options else ":0"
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
                    if interrupt and process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                    log, _ = process.communicate(timeout=8)
                    if expect_viewer:
                        self.assertIn("PlotJuggler is still open", log)
                        auth = Path((root / "opened").read_text().strip())
                        self.assertTrue(auth.is_file())
                        self.assertFalse((root / "closed").exists())
                    else:
                        self.assertNotIn("PlotJuggler is still open", log)
                finally:
                    (root / "close-viewer").touch()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.communicate(timeout=5)
                if expect_viewer:
                    deadline = time.monotonic() + 3
                    while auth.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue((root / "closed").exists())
                    self.assertFalse(auth.exists())
                self.assertEqual(process.returncode, 130 if interrupt else 0, log)
                builder = "explicit" if options else "isolated" if interrupt else "default"
                self.assertEqual(
                    (root / "builders").read_text().splitlines(), [builder] * (2 + expect_viewer)
                )
                progress = "plain" if options else "tty"
                self.assertEqual((root / "progress").read_text().splitlines(), [progress] * 2)
                self.assertEqual((root / "published").exists(), not options)
                self.assertEqual((root / "opened").exists(), expect_viewer)
                bundle = next((root / "output/validation").iterdir())
                self.assertIn("check diagnostic", (bundle / "check.log").read_text())
                self.assertIn("mapping diagnostic", (bundle / "replay.log").read_text())
                self.assertNotIn("diagnostic", log)
                self.assertIn("Mapping 1/1 RGB frames", log)
                self.assertEqual((bundle / "audit.json").read_text().strip(), "{}")
                self.assertNotIn("{}", log)
                builds = (root / "builds").read_text().splitlines()
                self.assertEqual(["--pull --no-cache" in b for b in builds], [bool(options)] * 2)
                arch = env.get("TORCH_CUDA_ARCH_LIST", "8.6")
                self.assertIn(f"TORCH_CUDA_ARCH_LIST={arch} ", builds[1])
                for expected in (
                    "Interrupted (partial)" if interrupt else "Completed",
                    "1/613 frames" if interrupt else "1/1 frames",
                    "2345 MiB",
                    "PSNR 23.00",
                    "Too few poses",
                    "Report saved",
                ):
                    self.assertIn(expected, log)
