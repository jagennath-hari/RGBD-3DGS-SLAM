"""Display the demo's progress on the host while tee preserves the original logs."""

import queue
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

# Exact Hugging Face blob for the UniDepthV2 checkpoint pinned in stream.py.
# The Hub client renames <blob>.incomplete only after the download finishes.
WEIGHTS = Path(
    ".cache/docker/huggingface/hub/models--lpiccinelli--unidepth-v2-vitl14/blobs/"
    "101d4a941854e7f7ec6839a5a39bfe35bd5cc59ed65d8c5994a55607d8481541"
)
WEIGHT_BYTES = 1_415_494_210
COUNTS = re.compile(r"^(Mapping|Images scored|Depth pairs scored) (\d+)/(\d+)")
STAGES = {
    "Preparing UniDepthV2 weights": "Preparing UniDepthV2 weights",
    "Building mixed-precision": "Building TensorRT engine on this GPU",
    "Loading TensorRT": "Loading TensorRT engine",
    "Fixed camera estimated": "Verifying depth inference",
    "CUDA graph captured": "Preparing the first frame",
    "Starting online mapping": "Starting the mapper",
    "Writing /": "Preparing evaluation",
    'Downloading: "https://download.pytorch.org/models/alexnet': "Downloading LPIPS weights",
}


def bar(done, total):
    filled = min(16, 16 * done // total)
    return "[" + "#" * filled + "-" * (16 - filled) + "]"


def weights_status():
    if WEIGHTS.is_file():
        return "Loading UniDepthV2 weights"
    try:
        size = WEIGHTS.with_suffix(".incomplete").stat().st_size
    except OSError:
        return "Preparing UniDepthV2 weights"
    percent = min(99, 100 * size // WEIGHT_BYTES)
    return (
        f"Downloading UniDepthV2 {bar(size, WEIGHT_BYTES)} {percent:3d}% "
        f"{size / 1e6:.0f}/{WEIGHT_BYTES / 1e6:.0f} MB"
    )


def read_lines(events):
    # Torch reports AlexNet download progress with carriage returns.
    sys.stdin.reconfigure(newline=None, errors="replace")
    try:
        for line in sys.stdin:
            events.put(line.rstrip())
    finally:
        events.put(None)


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    terminal = sys.stdout.isatty()
    events = queue.Queue()
    threading.Thread(target=read_lines, args=(events,), daemon=True).start()
    stage = text = ""
    started = time.monotonic()
    active = False
    while True:
        try:
            line = events.get(timeout=0.25 if stage and terminal else None)
        except queue.Empty:
            line = ""  # Redraw during a quiet download or a long TensorRT build.
        if line is None:
            break

        if line:
            label = next((v for k, v in STAGES.items() if line.startswith(k)), "")
            if label:
                stage = text = label
                started = time.monotonic()
            elif stage == "Downloading LPIPS weights" and (m := re.match(r"\s*(\d+)%\|", line)):
                percent = int(m[1])
                if percent == 100:
                    stage = text = "Initializing Gaussian map"
                    started = time.monotonic()
                elif terminal:
                    text = f"{stage} {bar(percent, 100)} {percent}%"
                else:
                    continue
            elif match := COUNTS.match(line):
                stage = ""
                done, total = int(match[2]), int(match[3])
                text = f"{bar(done, total)} {line}" if terminal and total else line
            elif line.startswith("UniDepthV2 inference passed"):
                stage, text = "", "UniDepthV2 ready"
            elif line.startswith(
                (
                    "During mapping,",
                    "Waiting for calibration on ",
                    "Waiting for aligned depth on ",
                    "Listening for 640x480 RGB on ",
                    "Frame ",
                    "Replay interrupted",
                    "Evaluation interrupted",
                    "Viewer updates disabled",
                )
            ):
                stage, text = "", line
            else:
                continue
            active = terminal and bool(stage or COUNTS.match(line))
        elif not stage or not terminal:
            continue

        if stage == "Preparing UniDepthV2 weights":
            text = weights_status()
        if terminal:
            status = text
            if stage:
                elapsed = time.monotonic() - started
                spinner = "|/-\\"[int(elapsed * 4) % 4]
                minutes, seconds = divmod(int(elapsed), 60)
                status = f"{spinner} {minutes:02d}:{seconds:02d}  {text}"
            width = max(1, shutil.get_terminal_size().columns - 1)
            if len(status) > width and active:
                status = status.replace(" RGB frames", "")
            if len(status) > width and active:
                status = re.sub(r"\[[#-]{16}\] ", "", status)
            print(
                "\r\033[K" + (status[:width] if active else status),
                end="" if active else "\n",
                flush=True,
            )
        else:
            print(text, flush=True)
    if active:
        print()


if __name__ == "__main__":
    main()
