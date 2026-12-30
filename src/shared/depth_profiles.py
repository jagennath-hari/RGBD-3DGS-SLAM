"""Persist scale estimates without applying them to unrelated cameras or models."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


def identity(camera, backend, intrinsics):
    values = [float(x) for x in intrinsics]
    if not camera or len(values) != 4 or not all(0 < x < float("inf") for x in values):
        raise ValueError("Depth profiles require a camera ID and fixed intrinsics")
    # stream.py pins image size, model weights and token budgets. Conservative
    # invalidation also works on launch hosts that have no NumPy installation.
    spec = Path(__file__).with_name("stream.py").read_bytes()
    return dict(
        camera=camera,
        backend=backend,
        intrinsics=values,
        model_spec=hashlib.sha256(spec).hexdigest(),
    )


def profile_path(cache, key):
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return Path(cache) / "depth-profiles" / (digest + ".json")


def valid_scale(value):
    if type(value) not in (int, float) or not 0.2 <= value <= 5:
        raise ValueError("Expected a finite depth correction between 0.2 and 5")
    return value


def save(cache, key, scale, stats):
    path = profile_path(cache, key)
    record = dict(identity=key, scale=valid_scale(scale), calibration=stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(record, f, allow_nan=False, indent=2)
    Path(f.name).replace(path)
    return path


def load(cache, key):
    path = profile_path(cache, key)
    if not path.is_file():
        raise ValueError("No matching profile. Calibrate this camera, model and intrinsics first.")
    record = json.loads(path.read_text())
    if record["identity"] != key:
        raise ValueError("Mismatched depth profile")
    return valid_scale(record["scale"])


if __name__ == "__main__":
    cache, camera, backend, intrinsics = sys.argv[1:]
    try:
        print(f"{load(cache, identity(camera, backend, intrinsics.split(','))):.6f}")
    except (KeyError, OSError, TypeError, ValueError) as error:
        sys.exit(f"Cannot use depth profile for {camera} with {backend}. {error}")
