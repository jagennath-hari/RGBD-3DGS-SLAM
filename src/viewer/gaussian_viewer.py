"""Local Viser dashboard. Only the browser rasterizes the interactive view."""

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ros_output import ReferencePath

# Optical right/down/forward -> right/forward/up. Keep the saved map unchanged.
UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
BLUE = (87, 178, 255)
GREEN = (70, 223, 159)


def gaussians(rows):
    # Scale along local axes *before* rotating the ellipsoid into the display frame.
    rotations = Rotation.from_quat(rows[:, [7, 8, 9, 6]]).as_matrix().astype(np.float32)
    axes = (UP @ rotations) * rows[:, None, 3:6]
    return dict(
        centers=rows[:, :3] @ UP.T,
        covariances=axes @ axes.transpose(0, 2, 1),
        rgbs=rows[:, 10:13],
        opacities=rows[:, 13:14],
    )


def region_colors(ids):
    """Hash persistent IDs into stable colors, keeping unknown Gaussians gray."""
    hashed = np.asarray(ids, dtype=np.uint32) * np.uint32(2654435761)
    channels = np.stack([(hashed >> shift) & 255 for shift in (8, 16, 24)], axis=-1)
    colors = 0.15 + channels.astype(np.float32) * (0.85 / 255)
    colors[ids == 0] = 0.32
    return colors


def depth_colors(depth):
    # One scale for both depth panels. Invalid and uncovered pixels stay black.
    stops = np.array([[253, 221, 109], [43, 185, 162], [46, 91, 155], [57, 27, 85]])
    t = np.clip(np.nan_to_num(depth), 0, 5) * 0.6
    i = np.minimum(t.astype(int), 2)
    rgb = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[..., None]
    rgb[~np.isfinite(depth) | (depth <= 0)] = 0
    return rgb.astype(np.uint8)


def xy_plot(paths):
    """Match the ROS plot's original map XY axes, with equal metric scales."""
    image = Image.new("RGB", (480, 270), (24, 27, 34))
    draw = ImageDraw.Draw(image)
    points = np.vstack([p for p in paths if p])[:, :2]
    lo, hi = points.min(0), points.max(0)
    scale = min(440 / max(0.1, hi[0] - lo[0]), 230 / max(0.1, hi[1] - lo[1]))
    for path, color in zip(paths, (BLUE, GREEN)):
        if path:
            xy = (np.array(path)[:, :2] - (hi + lo) / 2) * [scale, -scale] + [240, 135]
            draw.line(xy.flatten().tolist(), fill=color, width=3)
            x, y = xy[-1]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    return np.asarray(image)


class Dashboard:
    def __init__(self, server, reference):
        self.server = server
        self.reference = reference
        self.paths = ([], [])
        self.frame = None
        self.center = None
        self.pose = None
        self.fov = math.radians(50)
        self.frustum = None
        self.map = None
        self.map_lock = threading.Lock()
        self.latest = None
        self.revision = None
        gui = server.gui
        gui.configure_theme(
            dark_mode=True,
            show_share_button=False,
            show_logo=False,
            brand_color=BLUE,
        )
        gui.main_panel.dock_right()
        self.status = gui.add_markdown("**Initializing** · Waiting for the first mapped frame")
        self.follow = gui.add_checkbox("Follow camera", False)
        self.overlays = gui.add_checkbox("Camera and path", True)
        self.regions = gui.add_checkbox("Feature regions", True, visible=False)
        reset = gui.add_button("Reset orbit")
        gui.add_markdown("**RGB** · Input / Map render")
        blank = np.zeros((240, 640, 3), dtype=np.uint8)
        self.rgb = gui.add_image(blank)
        depth_source = (
            "Sensor"
            if os.environ.get("SPLATSLAM_DEPTH_TOPIC")
            else os.environ.get("SPLATSLAM_DEPTH_NAME", "FoundationGeo")
        )
        gui.add_markdown(f"**Depth** · {depth_source} / Map render")
        self.depth = gui.add_image(blank)
        gui.add_markdown("0 m · Yellow &nbsp; → &nbsp; 5 m · Purple")
        gui.add_markdown("**XY** · Blue estimate" + (" / Green reference" if reference else ""))
        self.chart = gui.add_image(np.zeros((270, 480, 3), dtype=np.uint8), format="png")
        self.losses = gui.add_markdown("")
        self.overlay = server.scene.add_frame("/tracking", show_axes=False)
        server.on_client_connect(self.set_view)

        @reset.on_click
        def _(_event):
            self.follow.value = False
            self.move_cameras()

        @self.follow.on_update
        def _(_event):
            self.move_cameras()

        @self.overlays.on_update
        def _(_event):
            self.overlay.visible = self.overlays.value

        @self.regions.on_update
        def _(_event):
            # A toggle must still repaint after the last frame, without logging
            # another camera pose or requiring a live mapper.
            with self.map_lock:
                if self.latest is not None:
                    self.render_map(*self.latest)

    def render_map(self, splats, ids):
        if ids is not None and self.regions.value:
            splats = dict(splats, rgbs=region_colors(ids))
        if self.map is None:
            self.map = self.server.scene.add_gaussian_splats("/map", **splats)
        else:
            self.map.set_gaussians(**splats)

    def set_view(self, client):
        if self.center is None:
            return
        camera = client.camera
        with client.atomic():
            if self.follow.value:
                camera.position = self.pose[:, 3]
                camera.up_direction = -self.pose[:, 1]
                camera.look_at = self.pose[:, 3] + self.pose[:, 2]
                camera.fov = self.fov
            else:
                camera.position = self.center + [0.32, -2.45, 0.6]
                camera.up_direction = (0, 0, 1)
                camera.look_at = self.center
                camera.fov = math.radians(55)

    def move_cameras(self):
        for client in self.server.get_clients().values():
            self.set_view(client)

    def read_snapshot(self, path):
        """Consume only the latest atomic replacement, even across slow redraws."""
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return  # Before the first frame or after launcher cleanup.
        with stream:
            stat = os.fstat(stream.fileno())
            revision = (stat.st_ino, stat.st_mtime_ns)
            if revision == self.revision:
                return
            self.revision = revision
            with np.load(stream, allow_pickle=False) as data:
                self.update(dict(data))

    def update(self, data):
        scene = self.server.scene
        splats = gaussians(data["splats"])
        ids = data.get("region_id")
        with self.map_lock:
            self.latest = (splats, ids) if ids is not None else None
            self.regions.visible = ids is not None
            self.render_map(splats, ids)
        pose = data["pose"][:3]
        self.pose = UP @ pose
        self.fov = 2 * math.atan(data["rgb"].shape[0] / float(data["intrinsics"][1]))
        if self.frustum is None:
            self.frustum = scene.add_camera_frustum(
                "/tracking/camera",
                self.fov,
                4 / 3,
                scale=0.1,
                color=(255, 184, 83),
                thickness=2,
                thickness_units="screen",
            )
        self.frustum.position = self.pose[:, 3]
        self.frustum.wxyz = Rotation.from_matrix(self.pose[:, :3]).as_quat()[[3, 0, 1, 2]]
        if self.center is None or self.follow.value:
            self.center = np.median(splats["centers"], axis=0)
            self.move_cameras()
        estimate, truth = self.paths
        frame = int(data["frame"])
        if "final_poses" in data:
            # Deferred optimization replaces the local trajectory, including
            # snapshots that arrived while the browser was still drawing.
            poses = data["final_poses"][:, :3]
            estimate[:] = poses[:, :, 3]
            if self.reference:
                truth.clear()
                # Re-anchor to the first matched corrected camera.
                self.reference.rotation = None
                for stamp, camera in zip(data["final_stamps"], poses):
                    point = self.reference.position(float(stamp), camera)
                    if point is not None:
                        truth.append(point)
        elif self.frame == frame:
            estimate[-1] = pose[:, 3].copy()
        else:
            estimate.append(pose[:, 3].copy())
            if self.reference:
                point = self.reference.position(float(data["stamp"]), pose)
                if point is not None:
                    truth.append(point)
        self.frame = frame
        if len(estimate) > 1:
            path = np.array(estimate) @ UP.T
            scene.add_line_segments(
                "/tracking/path",
                np.stack((path[:-1], path[1:]), axis=1),
                colors=BLUE,
                thickness=2,
                thickness_units="screen",
            )
        self.chart.image = xy_plot(self.paths)
        self.rgb.image = np.hstack((data["rgb"], data["rendered"]))
        self.depth.image = depth_colors(np.hstack((data["depth"], data["rendered_depth"])))
        total = int(data["total"])
        progress = f" / {total}" if total else ""
        self.status.content = (
            f"**Frame {int(data['frame'])}{progress}** · {float(data['fps']):.2f} FPS"
            f"\n\n{len(splats['centers']):,} Gaussians"
        )
        self.losses.content = (
            f"Tracking loss {float(data['loss']):.4f} · Depth loss {float(data['depth_loss']):.4f}"
        )


class NotebookViewer:
    """Keep a notebook's final scene and downloads available until stop()."""

    def __init__(self, server, snapshot_path):
        self.server = server
        self.dashboard = Dashboard(server, None)
        self.snapshot = Path(snapshot_path)
        self.done = threading.Event()
        self.reader = threading.Thread(target=self._watch, daemon=True)
        self.reader.start()

    def _watch(self):
        while True:
            # Drain the last snapshot even when replay ends between polls.
            finished = self.done.wait(0.1)
            try:
                self.dashboard.read_snapshot(self.snapshot)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                print(f"Skipping viewer update ({error})", flush=True)
            if finished:
                return

    def _download(self, path):
        button = self.server.gui.add_button(f"Download {path.name}", order=0)

        @button.on_click
        def _(event):
            if event.client is None:
                return
            try:
                data = path.read_bytes()
            except OSError:
                button.disabled = True
                return
            event.client.send_file_download(path.name, data, save_immediately=True)

    def finish(self, evaluation_dir=None):
        self.done.set()
        self.reader.join()
        status = self.dashboard.status
        directory = Path(evaluation_dir) if evaluation_dir is not None else None
        if directory is not None:
            for filename in ("report.json", "gaussians.ply", "regions.npz"):
                path = directory / filename
                if path.is_file():
                    self._download(path)
        if self.dashboard.map is None:
            status.content = "**Mapping stopped** · No 3D snapshot available"
        elif directory is not None and (directory / "report.json").is_file():
            status.content += "\n\n**Report ready** · Explore the saved view"
        else:
            status.content += "\n\n**Mapping stopped** · Explore the saved view"

    def stop(self):
        self.done.set()
        self.reader.join()
        self.server.stop()


def main():
    import viser

    reference = Path("/reference/groundtruth.txt")
    server = viser.ViserServer(host="127.0.0.1", port=8080, label="SplatSLAM")
    dashboard = Dashboard(server, ReferencePath(reference) if reference.is_file() else None)
    print(f"Viewer ready http://127.0.0.1:{server.get_port()}", flush=True)
    live = Path("/live")
    while (live / "active").exists():
        dashboard.read_snapshot(live / "current.npz")
        time.sleep(0.05)
    dashboard.read_snapshot(live / "current.npz")
    dashboard.status.content += "\n\n**Mapping stopped** · Explore the saved view"
    # Keep the last snapshot in the browser after the launcher exits. Allow a reload.
    until = time.monotonic() + 5
    while time.monotonic() < until:
        if server.get_clients():
            until = time.monotonic() + 5
        time.sleep(0.25)
    server.stop()


if __name__ == "__main__":
    main()
