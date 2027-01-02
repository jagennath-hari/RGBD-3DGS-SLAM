"""Compose the latest sensor views for inline display in a notebook."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gaussian_viewer import BLUE, depth_colors, xy_plot


class NotebookPreview:
    def __init__(self, snapshot, title="Gaussian SLAM"):
        self.snapshot = snapshot
        self.title = title
        self.path = []
        self.frame = 0
        self.final = False

    def read(self):
        # The mapper atomically replaces a single file. A slow notebook can
        # skip a preview without buffering frames or blocking the tracker.
        with np.load(self.snapshot, allow_pickle=False) as data:
            frame = int(data["frame"])
            final = "final_poses" in data
            if self.final or frame < self.frame or (frame == self.frame and not final):
                return None
            self.frame = frame
            self.final = final
            if final:
                self.path[:] = data["final_poses"][:, :3, 3]
            else:
                self.path.append(data["pose"][:3, 3].copy())
            return self.draw(data)

    def draw(self, data):
        background = (24, 27, 34)
        panel = Image.new("RGB", (960, 584), background)
        draw = ImageDraw.Draw(panel)
        label = ImageFont.load_default(size=16)
        value = ImageFont.load_default(size=23)
        total = int(data["total"])
        draw.text((12, 10), self.title, fill=BLUE, font=label)
        draw.text((674, 10), f"Frame {self.frame} / {total}", font=label)
        draw.rectangle((0, 38, 959, 41), fill=(53, 59, 72))
        draw.rectangle((0, 38, int(959 * self.frame / total), 41), fill=BLUE)

        def view(x, y, title, pixels):
            draw.text((x, y), title, font=label)
            panel.paste(Image.fromarray(pixels), (x, y + 23))

        view(10, 48, "Input RGB", data["rgb"])
        view(340, 48, "Gaussian render", data["rendered"])
        view(10, 317, "Predicted depth", depth_colors(data["depth"]))
        view(340, 317, "Rendered depth", depth_colors(data["rendered_depth"]))

        draw.text((674, 48), "Estimated camera path (XY)", font=label)
        chart = Image.fromarray(xy_plot((self.path, [])))
        panel.paste(chart.resize((280, 158), Image.Resampling.LANCZOS), (672, 82))
        stats = [
            ("Gaussians", f"{int(data['gaussians']):,}"),
            ("Mapping FPS", f"{float(data['fps']):.2f}"),
            ("Tracking loss", f"{float(data['loss']):.5f}"),
            ("Depth loss", f"{float(data['depth_loss']):.5f}"),
        ]
        for i, (title, text) in enumerate(stats):
            y = 253 + i * 68
            draw.text((674, y), title, font=label)
            draw.text((674, y + 21), text, fill=BLUE, font=value)

        ramp = np.linspace(0.001, 5, 268)[None, :]
        panel.paste(Image.fromarray(depth_colors(ramp)).resize((268, 9)), (674, 532))
        draw.text((674, 547), "0 m", font=label)
        draw.text((909, 547), "5 m+", font=label)
        return panel
