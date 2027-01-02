"""Parity against unfiltered compositing. Use --benchmark [map.pt] for CUDA timings."""

import os
import statistics
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import _splatslam_rgbd as cuda
from gaussian_splatting_slam.tracking_raster import _raster_backend


def scene(height, width, count):
    """Make already-binned candidates including clipped and rotated footprints."""
    rng = torch.Generator(device="cuda").manual_seed(480)
    columns = (width + 15) // 16
    tiles = columns * ((height + 15) // 16)
    n = count * tiles
    ids = torch.arange(n, dtype=torch.int32, device="cuda")
    offsets = torch.arange(tiles + 1, dtype=torch.int32, device="cuda") * count
    bins = torch.stack((offsets[:-1], offsets[1:]), dim=1)
    tile = ids // count
    origin = torch.stack((tile % columns, tile // columns), dim=1) * 16
    samples = torch.rand((10, n), device="cuda", generator=rng)
    xy = (origin + 26 * samples[:2].T - 5).contiguous()
    a, c = 0.1 + 2 * samples[2:4]
    b = (a * c).sqrt() * (1.9 * samples[4] - 0.95)
    conics = torch.stack((a, b, c), dim=1)
    return height, width, ids, bins, xy, conics, samples[5:9].T.contiguous(), samples[9]


class SubtileChecks(unittest.TestCase):
    def test_selector(self):
        with patch.dict(os.environ, SPLAT_EXPERIMENTS="tiles"):
            self.assertIs(_raster_backend(), cuda)
        with patch.dict(os.environ, SPLAT_EXPERIMENTS="tiles,subtiles"):
            self.assertIs(_raster_backend(), cuda.subtiles)

    def test_compositing_and_gradients(self):
        # Partial tiles, empty bin, second batch, exact cutoff, nearly singular
        # conics and early termination within the first warp.
        args = scene(21, 19, 269)
        _, _, _, bins, xy, conics, _, opacity = args
        bins[2, 1] = bins[2, 0]
        xy[:16, 0] = 7
        xy[:16, 1] = torch.arange(16, device="cuda")
        opacity[:16] = 1 / 255
        opacity[16:18] = 1
        xy[16:18] = 1
        conics[18:20] = conics.new_tensor([[1, 0.999999, 1], [1, -1, 1]])
        slopes = xy * 0.0005
        ref = cuda.surface_forward(*args, slopes, True)
        got = cuda.subtiles.surface_forward(*args, slopes, True)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        image, trans, last = cuda.forward(*args)
        torch.testing.assert_close(
            cuda.subtiles.forward(*args), [image, trans, last], rtol=0, atol=0
        )
        torch.testing.assert_close(cuda.subtiles.visibility(*args), cuda.visibility(*args))
        # Visible mass and gradients use unordered floating-point atomic additions.
        torch.testing.assert_close(
            cuda.subtiles.evidence(*args), cuda.evidence(*args), atol=1e-5, rtol=1e-5
        )
        backward = (*args[2:], trans, last, image * 0.01, trans * 0.01)
        for name in ("backward", "mapping_backward", "surface_backward"):
            with self.subTest(name=name):
                values = (
                    backward + (slopes, trans * 0.01) if name == "surface_backward" else backward
                )
                torch.testing.assert_close(
                    getattr(cuda.subtiles, name)(*values),
                    getattr(cuda, name)(*values),
                    atol=1e-4,
                    rtol=1e-4,
                )


def saved_view(path):
    from gaussian_splatting_slam.tracking_raster import _project_tiles

    from scene import make_view

    data = torch.load(path, map_location="cuda", weights_only=True)
    model = SimpleNamespace(**data["model"])
    pose = model.means.new_tensor(data["world_from_cv"])
    camera = make_view(pose, data["intrinsics"], {"image": torch.empty(480, 640, 3)})
    h, w, ids, bins, xy, z, conics = _project_tiles(model, camera, 0.2)
    if ids is None:
        raise ValueError("Saved camera has no visible Gaussians")
    rgb = (model.features_dc * 0.28209479177387814 + 0.5).clamp_min(0)
    features = torch.cat((rgb, z[:, None]), dim=1)
    return h, w, ids, bins, xy, conics, features, model.opacities.sigmoid()


@torch.no_grad()
def benchmark(path=None):
    args = saved_view(path) if path else scene(480, 640, 128)
    image, trans, last = cuda.forward(*args)
    torch.testing.assert_close(cuda.subtiles.forward(*args), [image, trans, last], rtol=0, atol=0)
    backward = (*args[2:], trans, last, image, trans)
    print(torch.cuda.get_device_name(), path or "synthetic", "640x480, pre-binned", len(args[2]))
    for name, values in (("forward", args), ("backward", backward), ("mapping_backward", backward)):
        times = {cuda: [], cuda.subtiles: []}
        for trial in range(6):
            for backend in reversed(times) if trial % 2 else times:
                fn = getattr(backend, name)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100):
                    fn(*values)
                end.record()
                end.synchronize()
                if trial:
                    times[backend].append(start.elapsed_time(end) / 100)
        for backend, samples in times.items():
            print(f"{backend.__name__}.{name}  {statistics.median(samples):.3f} ms")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        benchmark(*sys.argv[2:])
    else:
        unittest.main()
