"""Exercise the real Bash pipelines and terminal Ctrl+C without Docker, network or GPU."""

import os
import pty
import runpy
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
    (root / "evaluation").mkdir()
    (root / "config").mkdir()
    shutil.copy(ROOT / "run.sh", root)
    for name in (
        "start-splatslam.sh",
        "validate-splatslam.sh",
        "evaluate-splatslam.sh",
        "docker-common.sh",
        "summarize-splatslam.py",
        "splatslam-progress.py",
    ):
        shutil.copy(ROOT / "scripts" / name, root / "scripts")
    shutil.copy(ROOT / "config/docker.env", root / "config")
    stub(root / "id", "echo 1000")
    stub(root / "xdg-open", 'echo "$1" > url')
    stub(
        root / "mktemp",
        """
if [[ ${2:-} == /dev/shm/splatslam.* ]]; then exec /usr/bin/mktemp -d; fi
exec /usr/bin/mktemp "$@"
""",
    )
    stub(
        root / "git",
        """
if [[ $1 == submodule ]]; then
    if [[ "$*" == 'submodule update --init -- SplatSLAM' ]]; then
        mkdir -p SplatSLAM/gaussian_splatting_slam
        touch SplatSLAM/gaussian_splatting_slam/online.py
        exit 0
    fi
    [[ "$*" == 'submodule update --init -- SplatSLAM FoundationGeo' ]]
    mkdir -p SplatSLAM/gaussian_splatting_slam FoundationGeo/foundationgeo/model
    touch SplatSLAM/gaussian_splatting_slam/online.py FoundationGeo/foundationgeo/model/v1.py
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
        if [[ "$*" == *"--target gaussian-viewer"* ]]; then
            touch viewer-build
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
        [[ "$*" != *--gpus* && "$*" == *"/groundtruth.txt:/reference/groundtruth.txt:ro"* ]]
        for arg in "$@"; do
            if [[ $arg == *:/live:ro ]]; then echo "${arg%%:*}" > opened; fi
        done
        [[ -f $(cat opened)/active ]]
        echo 'Viewer ready http://127.0.0.1:8091'
        while [[ ! -f close-viewer && -f opened && $SECONDS -lt 15 ]]; do sleep .02; done
        touch closed ;;
    *experiment.py*|*evaluation.export*) [[ "$*" == *sha256:mapper* ]] ;;
    *) [[ "$*" == *sha256:depth* ]] ;;
esac
case "$*" in
    *--check*) [[ "$*" != *experiment.py* ]]; echo 'check diagnostic' >&2; exit 0 ;;
    *evaluation.export*)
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
        [[ "$*" == *RGBD_SLAM_REVISION=abc123* ]]
        if [[ -f opened ]]; then
            [[ "$*" == *"$(cat opened):/live "* && "$*" == *SPLATSLAM_LIVE_MAP=1* ]]
            touch "$(cat opened)/current.npz"
        else
            [[ "$*" != *:/live* && "$*" != *SPLATSLAM_LIVE_MAP=1* ]]
        fi
        [[ "$*" == *"--profile splatslam-rgbd"* ]]
        echo 'mapping diagnostic' >&2
        echo 'Mapping 1/1 RGB frames' >&2
        for arg in "$@"; do
            if [[ $arg == *:/output ]]; then run=${arg%:/output}/fr1-desk-online-test; fi
        done
        read -r frame
        [[ $frame == frame ]]
        echo "$*" > mapper-args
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
        [[ "$*" == *"--backend ${EXPECTED_BACKEND:-foundationgeo-trt}"* ]]
        trap 'echo interrupted; exit 0' INT
        echo frame
        if [[ -f complete ]]; then echo complete; exit 0; fi
        while true; do sleep .05; done ;;
esac
""",
    )
    (root / "evaluation/audit.py").write_text("""
import sys, pathlib
if '--ros-receipts' in sys.argv:
    assert pathlib.Path(sys.argv[-1]).read_text().strip() == 'received'
print('{}')
""")


class ValidationLauncher(unittest.TestCase):
    def test_terminal_progress(self):
        script = ROOT / "scripts/splatslam-progress.py"
        progress = runpy.run_path(str(script))
        master, terminal = pty.openpty()
        os.set_blocking(master, False)
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / progress["WEIGHTS"]
            blob.parent.mkdir(parents=True)
            with blob.with_suffix(".incomplete").open("wb") as partial:
                partial.truncate(progress["WEIGHT_BYTES"] // 2)
            lines = (
                "Preparing FoundationGeo weights ...\n"
                "hidden diagnostic\n"
                "Building FoundationGeo TensorRT DINOv3 engine on this GPU\n"
                "Loading FoundationGeo TensorRT 10 engine example.plan\n"
                "FoundationGeo inference passed\n"
                "Building FoundationGeo TensorRT decoder on this GPU\n"
                "Loaded foundationgeo-decoder-demo.plan with 210 MiB context\n"
                "FoundationGeo CUDA graph verified against eager predictions\n"
                'Downloading: "https://download.pytorch.org/models/alexnet.pth"\n'
                "\r 25%|## |\r100%|###|\n"
                "Mapping 1/2 RGB frames\nImages scored 2/2\nDepth pairs scored 1/4\n"
            )

            def render(columns):
                subprocess.run(
                    ["python3", script],
                    cwd=directory,
                    input=lines,
                    text=True,
                    stdout=terminal,
                    check=True,
                    timeout=5,
                    env=dict(os.environ, COLUMNS=str(columns)),
                )
                return os.read(master, 4096).decode()

            display = render(100)
            self.assertIn("Downloading FoundationGeo [########--------]  50%", display)
            self.assertIn("00:00  Building the FoundationGeo encoder on this GPU", display)
            self.assertIn("Building the FoundationGeo decoder on this GPU", display)
            self.assertIn("Preparing FoundationGeo CUDA graph", display)
            self.assertIn("Downloading LPIPS weights [####------------] 25%", display)
            self.assertIn("[########--------] Mapping 1/2", display)
            self.assertIn("[################] Images scored 2/2", display)
            self.assertIn("[####------------] Depth pairs scored 1/4", display)
            self.assertNotIn("hidden diagnostic", display)
            narrow = render(40).replace("\x1b[K", "")
            self.assertIn("00:00  Downloading FoundationGeo  50%", narrow)
            self.assertIn("00:00  Building the FoundationGeo", narrow)
            self.assertTrue(all(len(row) < 40 for row in narrow.splitlines()))
            blob.touch()
            plain = subprocess.check_output(
                ["python3", script], cwd=directory, input=lines, text=True
            )
            self.assertIn("Loading FoundationGeo weights", plain)
            self.assertNotIn("Downloading FoundationGeo", plain)
            self.assertNotIn("\x1b", plain)
            self.assertIn("FoundationGeo ready", plain)

    def test_calibrated_camera_starts_without_predictor_or_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout(root)
            stub(
                root / "docker",
                """
case "$1" in
    info|buildx) exit 0 ;;
    build) echo "$*" >> builds; echo sha256:test > "$3"; exit 0 ;;
    run) ;;
    *) exit 1 ;;
esac
[[ "$*" != *groundtruth* && "$*" != *:/data* && "$*" != *--check* ]]
case "$*" in
    *predict.py*)
        [[ "$*" == *SPLATSLAM_INFO_TOPIC=/info* && "$*" == *SPLATSLAM_DEPTH_TOPIC=/depth* ]]
        [[ "$*" != *--gpus* ]]
        echo frame ;;
    *experiment.py*)
        [[ "$*" == *SPLATSLAM_SEQUENCE=live* ]]
        grep -qx frame
        echo saved ;;
    *ros_output.py*) grep -qx saved ;;
    *) exit 1 ;;
esac
""",
            )
            log = subprocess.check_output(
                [
                    "./run.sh",
                    "--rgb-topic",
                    "/rgb",
                    "--camera-info-topic",
                    "/info",
                    "--depth-topic",
                    "/depth",
                ],
                cwd=root,
                env=dict(
                    os.environ, DISPLAY="", WAYLAND_DISPLAY="", PATH=f"{root}:{os.environ['PATH']}"
                ),
                text=True,
                timeout=8,
            )
            self.assertIn("--target sensor", (root / "builds").read_text())
            self.assertIn("Saved live map", log)
            self.assertFalse((root / "FoundationGeo").exists())
            self.assertFalse((root / "data").exists())

    def test_foundationgeo_replay(self):
        for backend in ("foundationgeo", "foundationgeo-trt"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                checkout(root)
                (root / "complete").touch()
                env = dict(
                    os.environ, PATH=f"{root}:{os.environ['PATH']}", EXPECTED_BACKEND=backend
                )
                subprocess.run(
                    ["./run.sh", "--headless", "--no-ros", "--depth-backend", backend],
                    cwd=root,
                    env=env,
                    check=True,
                    capture_output=True,
                    timeout=8,
                )
                self.assertTrue((root / "FoundationGeo/foundationgeo/model/v1.py").is_file())
                self.assertIn(f"--target {backend}", (root / "builds").read_text())
                args = (root / "mapper-args").read_text().split()
                self.assertIn(f"DEPTH_BACKEND={backend}", args)
                self.assertIn("--semantics", args)
                subprocess.run(
                    [
                        "./run.sh",
                        "--headless",
                        "--no-ros",
                        "--depth-backend",
                        backend,
                        "--no-semantics",
                    ],
                    cwd=root,
                    env=env,
                    check=True,
                    capture_output=True,
                    timeout=8,
                )
                self.assertNotIn("--semantics", (root / "mapper-args").read_text().split())

    def test_orb_step_limit_and_sparse_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout(root)
            (root / "complete").touch()
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
            cmd = ["./run.sh", "--headless", "--no-ros"]
            for extra, steps, stride in (
                ([], 60, 1),
                (["--motion-prior", "orb-pnp"], 60, 1),
                (["--motion-prior", "none"], 100, 1),
                (["--tracking-steps", "20", "--stride", "8"], 20, 8),
            ):
                subprocess.run(
                    cmd + extra, cwd=root, env=env, check=True, capture_output=True, timeout=8
                )
                args = (root / "mapper-args").read_text().split()
                expected_prior = extra[1] if "--motion-prior" in extra else "orb-xfeat"
                self.assertEqual(args[args.index("--motion-prior") + 1], expected_prior)
                for flag, expected in (("--tracking-steps", steps), ("--stride", stride)):
                    self.assertEqual(args[args.index(flag) + 1], str(expected))
            self.assertNotIn("--revisit", args)
            invalid = subprocess.run(
                cmd + ["--motion-prior", "orb-pnp", "--revisit"],
                cwd=root,
                env=env,
                capture_output=True,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn(b"orb-xfeat", invalid.stderr)
            subprocess.run(
                cmd + ["--revisit"],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
                timeout=8,
            )
            self.assertIn("--revisit", (root / "mapper-args").read_text().split())
            calibration = "517.3,516.5,318.6,255.3"
            run = cmd + ["--intrinsics", calibration]
            subprocess.run(run, cwd=root, env=env, check=True, capture_output=True, timeout=8)
            args = (root / "mapper-args").read_text().split()
            self.assertIn(f"SPLATSLAM_INTRINSICS={calibration}", args)
            # A replay scales its predictions without selecting the live camera.
            scaled = run + ["--depth-scale", "1.261"]
            subprocess.run(scaled, cwd=root, env=env, check=True, capture_output=True, timeout=8)
            args = (root / "mapper-args").read_text().split()
            self.assertIn("SPLATSLAM_DEPTH_SCALE=1.261", args)
            self.assertNotIn("SPLATSLAM_SEQUENCE=live", args)
            for extra in (["--intrinsics", "500,500,320"], ["--rgb-topic", "/rgb", *run[-2:]]):
                command = ["./run.sh", *extra]
                invalid = subprocess.run(command, cwd=root, env=env, capture_output=True)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertRegex(invalid.stderr, b"FX,FY,CX,CY|camera-info-topic")
            for flag in ("--stride", "--tracking-steps"):
                invalid = subprocess.run(cmd + [flag, "0"], cwd=root, env=env, capture_output=True)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn(b"positive integer", invalid.stderr)

    def test_report_and_viewer_lifetime(self):
        master, terminal = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)
        no_display = ["--fresh-build", "--sequence", "fr1-desk", "--no-ros"]
        for options, interrupt in (
            ([], False),
            ([], True),
            (no_display, True),
            (["--headless"], False),
        ):
            with (
                self.subTest(options=options, interrupt=interrupt),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                checkout(root)
                expect_viewer = not options
                if not interrupt:
                    (root / "complete").touch()
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
                env["DISPLAY"] = "" if options == no_display else ":0"
                env.pop("WAYLAND_DISPLAY", None)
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
                        self.assertIn("Keep the Gaussian viewer tab open", log)
                        url = (root / "url").read_text().strip()
                        self.assertEqual(url, "http://127.0.0.1:8091")
                        self.assertIn(url, log)
                        self.assertFalse(Path((root / "opened").read_text().strip()).exists())
                        self.assertFalse((root / "closed").exists())
                    else:
                        self.assertNotIn("Keep the Gaussian viewer tab open", log)
                finally:
                    (root / "close-viewer").touch()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.communicate(timeout=5)
                if expect_viewer:
                    deadline = time.monotonic() + 3
                    while not (root / "closed").exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue((root / "closed").exists())
                self.assertEqual(process.returncode, 130 if interrupt else 0, log)
                progress = "plain" if options else "tty"
                self.assertEqual((root / "progress").read_text().splitlines(), [progress] * 2)
                self.assertEqual((root / "published").exists(), "--no-ros" not in options)
                self.assertEqual((root / "viewer-build").exists(), expect_viewer)
                self.assertEqual((root / "url").exists(), expect_viewer)
                self.assertEqual((root / "opened").exists(), expect_viewer)
                bundle = next((root / "output/validation").iterdir())
                self.assertIn("check diagnostic", (bundle / "check.log").read_text())
                self.assertIn("mapping diagnostic", (bundle / "replay.log").read_text())
                self.assertNotIn("diagnostic", log)
                self.assertIn("Mapping 1/1 RGB frames", log)
                self.assertEqual((bundle / "audit.json").read_text().strip(), "{}")
                self.assertNotIn("{}", log)
                builds = (root / "builds").read_text().splitlines()
                self.assertEqual(
                    ["--pull --no-cache" in b for b in builds], ["--fresh-build" in options] * 2
                )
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
