"""Local Viser dashboard. Only the browser rasterizes the interactive view."""

import math
import os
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
        self.center = None
        self.pose = None
        self.fov = math.radians(50)
        self.frustum = None
        self.map = None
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
        reset = gui.add_button("Reset orbit")
        gui.add_markdown("**RGB** · Input / Map render")
        blank = np.zeros((240, 640, 3), dtype=np.uint8)
        self.rgb = gui.add_image(blank)
        depth_source = "Sensor" if os.environ.get("SPLATSLAM_DEPTH_TOPIC") else "UniDepthV2"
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

    def update(self, data):
        scene = self.server.scene
        splats = gaussians(data["splats"])
        if self.map is None:
            self.map = scene.add_gaussian_splats("/map", **splats)
        else:
            self.map.set_gaussians(**splats)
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
        estimate.append(pose[:, 3].copy())
        if self.reference:
            point = self.reference.position(float(data["stamp"]), pose)
            if point is not None:
                truth.append(point)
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


def main():
    import viser

    reference = Path("/reference/groundtruth.txt")
    server = viser.ViserServer(host="127.0.0.1", port=8080, label="SplatSLAM")
    dashboard = Dashboard(server, ReferencePath(reference) if reference.is_file() else None)
    print(f"Viewer ready http://127.0.0.1:{server.get_port()}", flush=True)
    live = Path("/live")
    previous = None
    while (live / "active").exists():
        try:
            path = live / "current.npz"
            revision = path.stat().st_mtime_ns
            if revision != previous:
                with np.load(path, allow_pickle=False) as data:
                    dashboard.update(dict(data))
                previous = revision
        except FileNotFoundError:
            pass  # Before the first map, or during launcher cleanup.
        time.sleep(0.05)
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
