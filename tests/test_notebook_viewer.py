"""The optional public link must never prevent notebook replay."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from notebooks.live_viewer import LiveViewer


class NotebookLauncherTests(unittest.TestCase):
    @patch.dict(os.environ, KAGGLE_KERNEL_RUN_TYPE="Batch")
    @patch("notebooks.live_viewer.subprocess.Popen")
    def test_batch_never_shares(self, launch):
        viewer = LiveViewer()
        viewer.start(Path("."), Path("."))
        viewer.finish()
        launch.assert_not_called()
        self.assertIsNone(viewer.url)

    @patch.dict(os.environ, KAGGLE_KERNEL_RUN_TYPE="Interactive")
    @patch("notebooks.live_viewer.subprocess.Popen")
    @patch("notebooks.live_viewer.select.select", return_value=([], [], []))
    def test_timeout_releases_viewer_and_allows_retry(self, select, launch):
        viewer = LiveViewer()
        process = launch.return_value
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            viewer.start(Path(tmp), Path(tmp))
            self.assertIsNone(viewer.url)
            process.stdin.close.assert_called_once()
            select.return_value = ([process.stdout], [], [])
            process.stdout.readline.return_value = "https://example.invalid/\n"
            viewer.start(Path(tmp), Path(tmp))
            self.assertEqual(viewer.url, "https://example.invalid/")
            viewer.finish()
            process.stdin.write.assert_called_once_with("finish\n")
            viewer.stop()
            self.assertIsNone(viewer.url)
