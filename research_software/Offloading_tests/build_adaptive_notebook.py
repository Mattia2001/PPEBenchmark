"""Regenerate 01_adaptive_field_analysis.ipynb from its audited # %% source."""

import hashlib
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
source = (folder / "adaptive_field_analysis_source.py").read_text(encoding="utf-8")
cells = []
kind, lines = None, []


def finish():
    if kind is None:
        return
    body = "".join(lines).rstrip() + "\n"
    cell_id = hashlib.sha256(f"{len(cells)}:{body}".encode()).hexdigest()[:12]
    common = {"id": cell_id, "metadata": {}, "source": body.splitlines(keepends=True)}
    cells.append({"cell_type": "markdown", **common} if kind == "markdown" else
                 {"cell_type": "code", **common, "execution_count": None, "outputs": []})


for line in source.splitlines(keepends=True):
    if line.startswith("# %%"):
        finish()
        kind = "markdown" if "[markdown]" in line else "code"
        lines = []
    elif kind == "markdown":
        if not line.strip():
            lines.append(line)
        elif line.startswith("# "):
            lines.append(line[2:])
        elif line.startswith("#"):
            lines.append(line[1:])
        else:
            raise ValueError("Uncommented markdown source")
    elif kind == "code":
        lines.append(line)
finish()
notebook = {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "PPE RL (WSL)",
                                        "language": "python", "name": "ppe-rl"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
destination = folder / "01_adaptive_field_analysis.ipynb"
destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(destination, len(cells), "cells")
