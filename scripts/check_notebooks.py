"""Check the Kaggle notebooks offline without executing any cells."""

import ast
import json
import re
from pathlib import Path

import nbformat

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def check_notebook(path: Path, *, gpu: bool) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    nbformat.validate(notebook)
    settings = notebook["metadata"].get("kaggle", {})
    if settings.get("isGpuEnabled") is not gpu:
        raise ValueError(f"{path} requires isGpuEnabled={gpu}")

    revisions = []
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        filename = f"{path} (cell {index})"
        tree = ast.parse("".join(cell["source"]), filename)
        compile(tree, filename, "exec")
        if gpu:
            for statement in tree.body:
                match statement:
                    case ast.Assign(targets=[ast.Name(id="revision")], value=value):
                        revisions.append(value)

    if gpu:
        match revisions:
            case [ast.Constant(value=str(sha))] if re.fullmatch(r"[0-9a-fA-F]{40}", sha):
                return
            case _:
                raise ValueError(f"{path} must pin revision to one full Git commit SHA")


if __name__ == "__main__":
    check_notebook(NOTEBOOKS / "kaggle.ipynb", gpu=True)
    check_notebook(NOTEBOOKS / "kaggle-results.ipynb", gpu=False)
