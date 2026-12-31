# Contributing

Start a focused branch from an up-to-date `main`. Clone with
`--recurse-submodules` as shown in the [README](../README.md#run-the-demo).
For a tour of the pipeline, see [the code map in AGENTS.md](../AGENTS.md#trace-a-frame).

## Local checks

From the repository root on Linux, set up the development environment once.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "pip>=25.1"
python -m pip install --group dev
pre-commit install
```

Activate the environment in each new shell. These checks run without a GPU.

```bash
pre-commit run --all-files
python -m unittest discover -s tests
bash tests/test-docker-launchers.sh
```

The hooks report issues without editing files. Use `ruff format` to apply
formatting. Ruff checks Python files across the project. Pyright starts with
the stream format, run summary and notebook validator listed in
[pyproject.toml](../pyproject.toml). For CUDA or live camera changes, see
the [GPU and ROS 2 tests](../tests/README.md).

## Pull requests

Open a pull request against `main`. Explain the behavior change, include a
regression test for a bug fix, and list the checks you ran or skipped. Update
the relevant [documentation](../docs/README.md) when changing usage or defaults.

For tracking or mapping changes, compare the same frames on the same GPU.
Record the sequence, stride, tracking budget and frame count alongside
the relevant [report metrics](../docs/splatslam-evaluation.md). Mark partial
runs clearly. The [ORB + PnP comparison](../docs/orb-pnp.md) is an example.

Keep the branch up to date, resolve review conversations and wait for
required checks to pass before merging.

The repository lists @jagennath-hari and @alepot55 as code owners. Either
maintainer can merge their own pull request once it is up to date, the
required checks pass and review conversations are resolved. Code owner
review requests are advisory.
