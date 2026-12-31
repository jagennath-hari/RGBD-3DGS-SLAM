"""Run the isolated Kaggle environments and stream progress to IPython."""

import os
import signal
import subprocess
from html import escape
from pathlib import Path

from IPython.display import HTML, FileLink, clear_output, display
from live_viewer import LiveViewer


class NotebookRun:
    def __init__(self, scratch):
        self.scratch = Path(scratch)
        self.viewer = LiveViewer()

    def _show_link(self):
        if self.viewer.url:
            url = escape(self.viewer.url)
            display(
                HTML(
                    f'<a href="{url}" target="_blank" rel="noopener noreferrer">'
                    "<b>Open live 3D viewer</b></a>"
                )
            )
        elif self.viewer.problem:
            print(self.viewer.problem, "Continuing with the inline preview.")

    def setup(self):
        self._run("setup")

    def replay(self, bundle, *, sequence="fr1-desk", use_wheels=False, experiments=()):
        if not isinstance(use_wheels, bool):
            raise ValueError("Set use_wheels to True or False")
        self.viewer.start(self.scratch, bundle)
        self._show_link()
        try:
            self._run("replay", bundle, sequence, use_wheels, experiments)
        finally:
            self.viewer.finish()

        report = next(bundle.glob("*-online-*/evaluation/report.json"), None)
        if report is None:
            raise RuntimeError(f"No report saved. See {self.scratch / 'replay.log'}")
        print("Download results")
        for name in (
            "report.json",
            "gaussians.ply",
            "regions.npz",
            "trajectory-final.txt",
        ):
            path = report.with_name(name)
            if path.is_file():
                display(FileLink(str(path.relative_to(Path.cwd()))))
        return report

    def _preview(self, env, bundle, title):
        snapshot = bundle / "preview.npz"
        env["SPLATSLAM_PREVIEW"] = str(snapshot)
        if self.viewer.url:
            env["SPLATSLAM_PREVIEW_SPLATS"] = "1"
        try:
            from notebook_preview import NotebookPreview
        except ImportError as error:
            print(f"Preview unavailable ({error}). Continuing with text progress.")
            return None
        return NotebookPreview(snapshot, title)

    def _run(self, stage, bundle=None, sequence=None, use_wheels=False, experiments=()):
        env = os.environ.copy()
        command = ["bash", f"notebooks/{stage}.sh", self.scratch]
        preview = None
        if bundle is not None:
            command.extend([bundle, sequence, "wheels" if use_wheels else "rgb"])
            env["SPLAT_EXPERIMENTS"] = ",".join(experiments)
            mode = "RGB + wheels" if use_wheels else "RGB only"
            preview = self._preview(env, bundle, f"{sequence}    /    {mode}")

        log = self.scratch / f"{stage}.log"
        with (
            log.open("w") as out,
            subprocess.Popen(
                command,
                cwd=self.scratch / "repo",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            ) as process,
        ):
            try:
                for line in process.stdout:
                    out.write(line)
                    if preview and line.startswith("Mapping ") and preview.snapshot.is_file():
                        try:
                            panel = preview.read()
                        except (
                            ImportError,
                            OSError,
                            ValueError,
                            KeyError,
                            TypeError,
                        ) as error:
                            print(f"Preview unavailable ({error}). Continuing with text progress.")
                            preview = None
                        else:
                            if panel is not None:
                                clear_output(wait=True)
                                self._show_link()
                                display(panel)
                                continue
                    if bundle is not None or line.startswith(
                        (
                            "Installing",
                            "Preparing",
                            "Building Gaussian",
                            "Downloading",
                            "NVIDIA",
                            "Viewer installation",
                        )
                    ):
                        print(line.rstrip(), flush=True)
            except KeyboardInterrupt:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                print(
                    "Waiting for the current operation to stop and save results.",
                    flush=True,
                )
                for line in process.stdout:
                    out.write(line)
                    print(line.rstrip(), flush=True)
            status = process.wait()
        if status and not (status == 130 and bundle is not None):
            print("\n".join(log.read_text().splitlines()[-20:]))
            raise RuntimeError(f"{stage} failed. See {log}")
