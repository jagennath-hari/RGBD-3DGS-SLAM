"""Run Viser separately from the notebook kernel and both GPU environments."""

from contextlib import redirect_stdout, suppress
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit


def serve(bundle):
    import viser
    from gaussian_viewer import NotebookViewer

    server = viser.ViserServer(host="127.0.0.1", port=8080, label="SplatSLAM")
    viewer = NotebookViewer(server, bundle / "preview.npz")
    try:
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive":
            url = server.request_share_url(verbose=False)
            if not url:
                print("Viser could not create a public link.", file=sys.__stdout__, flush=True)
                return
            if not reachable(url):
                print("Viser link did not serve the viewer.", file=sys.__stdout__, flush=True)
                return
        else:
            url = f"http://127.0.0.1:{server.get_port()}"
        # stdout carries only the startup result. EOF on stdin means the notebook
        # closed or started a new run, even if the kernel exited unexpectedly.
        print(url, file=sys.__stdout__, flush=True)
        if sys.stdin.readline() == "finish\n":
            viewer.finish(next(bundle.glob("*-online-*/evaluation"), None))
            sys.stdin.read()
    finally:
        viewer.stop()


def reachable(url):
    """The relay may issue a URL before its data connection is usable."""
    import requests

    if urlsplit(url).scheme != "https":
        return False
    for delay in (0, 1):
        time.sleep(delay)
        try:
            with requests.get(url, stream=True, timeout=4, allow_redirects=False) as response:
                header = response.raw.read(4096, decode_content=True)
                if response.status_code == 200 and b"<title>Viser</title>" in header:
                    return True
        except (OSError, requests.RequestException):
            pass
    return False


class LiveViewer:
    def __init__(self):
        self.process = None
        self.url = None
        self.problem = None

    def start(self, scratch, bundle):
        self.stop()
        self.problem = None
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch":
            return
        print("Starting the interactive Gaussian viewer ...", flush=True)
        log = scratch / "viewer.log"
        try:
            with log.open("w") as stream:
                self.process = subprocess.Popen(
                    [scratch / "viewer/bin/python", "-I", "-u", Path(__file__).resolve(), bundle],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stream,
                    text=True,
                    start_new_session=True,
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1"),
                )
            # Bound the external sharing handshake, which can otherwise stall replay.
            if select.select([self.process.stdout], [], [], 20)[0]:
                url = self.process.stdout.readline().strip()
                if url.startswith(("https://", "http://127.0.0.1:")):
                    self.url = url
                else:
                    self.problem = url or "Viser failed to start."
            else:
                self.problem = "Viser startup timed out."
        except OSError:
            self.problem = "Viewer installation unavailable."
        finally:
            if not self.url:
                self.stop()
                print(f"Viewer log: {log}", flush=True)

    def finish(self):
        if self.process is not None:
            try:
                self.process.stdin.write("finish\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                self.stop()

    def stop(self):
        if self.process is None:
            return
        process, self.process, self.url = self.process, None, None
        with suppress(BrokenPipeError):
            process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            # Viser can spawn a relay worker and a multiprocessing manager.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        process.stdout.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src/viewer"), str(root / "src/shared")]
    with redirect_stdout(sys.stderr):
        serve(Path(sys.argv[1]))
