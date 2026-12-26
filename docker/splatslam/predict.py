"""Run one UniDepthV2 prediction per arriving RGB frame. Stdout carries only packets."""

import argparse
import os
from pathlib import Path

from stream import HEIGHT, K, WEIGHTS, WIDTH, write_frame


def images(args):
    import cv2
    import numpy as np

    if args.check:
        yield 0.0, np.random.default_rng(42).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        return
    index = 0
    with Path("/data/rgb.txt").open() as rows:
        for row in rows:
            row = row.partition("#")[0].strip()
            if not row:
                continue
            stamp, name = row.split()
            index += 1
            if index <= args.start or (index - 1 - args.start) % args.stride:
                continue
            if Path(name).parent != Path("rgb"):
                raise ValueError(f"Expected a relative rgb/ path, got {name}")
            image = cv2.imread(str(Path("/data") / name))
            if image is None or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"Invalid Freiburg 3 RGB frame {name}")
            yield float(stamp), cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(pipe):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--start", type=int, default=60)
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()
    model = torch.hub.load(
        "/opt/UniDepth",
        "UniDepth",
        version="v2",
        backbone="vitl14",
        pretrained=False,
        source="local",
    )
    path = hf_hub_download("lpiccinelli/unidepth-v2-vitl14", "pytorch_model.bin", revision=WEIGHTS)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval().cuda()
    frames = images(args)
    with torch.inference_mode():
        for _ in range(1 if args.check else args.frames + 1):
            frame = next(frames, None)
            if frame is None:
                raise ValueError("Insufficient RGB frames for mapping and next-view evaluation")
            stamp, rgb = frame
            camera = torch.tensor(K[None], dtype=torch.float32)
            result = model.infer(torch.from_numpy(rgb).permute(2, 0, 1), camera)
            depth = result["depth"][0, 0].float().cpu().numpy()
            if not (np.isfinite(depth) & (depth > 0)).any():
                raise RuntimeError("Invalid UniDepthV2 prediction")
            if args.check:
                print(f"UniDepthV2 GPU inference passed, depth shape {depth.shape}")
            else:
                free, total = torch.cuda.mem_get_info()
                write_frame(
                    pipe, stamp, rgb, depth, torch.cuda.max_memory_allocated(), total - free
                )
            del result


if __name__ == "__main__":
    # Redirect library and native logging before importing Torch.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)
        main(stream)
