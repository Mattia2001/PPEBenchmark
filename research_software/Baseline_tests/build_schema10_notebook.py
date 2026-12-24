"""Mechanically convert the audited # %% source into a standalone .ipynb.

Only standard-library modules are required. Run from any directory:
python Baseline_tests/build_schema10_notebook.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
source = (folder / "schema10_colab_analysis_source.py").read_text(encoding="utf-8")
cells = []
kind = None
lines = []


def finish() -> None:
    if kind is None:
        return
    body = "".join(lines).rstrip() + "\n"
    cell_id = hashlib.sha256(f"{len(cells)}:{body}".encode()).hexdigest()[:12]
    if kind == "markdown":
        cells.append({"cell_type": "markdown", "id": cell_id, "metadata": {},
                      "source": body.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "id": cell_id, "metadata": {},
                      "execution_count": None, "outputs": [],
                      "source": body.splitlines(keepends=True)})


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
            raise ValueError("Markdown cell contains un-commented source")
    elif kind == "code":
        lines.append(line)
finish()
notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "colab": {"name": "schema10_single_experiment_analysis.ipynb"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
destination = folder / "schema10_single_experiment_analysis.ipynb"
destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {destination} with {len(cells)} cells")
