"""Read-only repeated finite-output check for original and candidate W8A32."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter


def check(path):
    data = path.read_bytes()
    interpreter = Interpreter(model_content=data, num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    shape = tuple(int(x) for x in inp["shape"])
    samples = {
        "zero": np.zeros(shape, dtype=np.float32),
        "gradient": (np.arange(np.prod(shape), dtype=np.int64) * 37 + 17).astype(np.int64).reshape(shape) % 256 / 255.0,
    }
    result = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "cases": []}
    for name, value in samples.items():
        value = value.astype(np.float32)
        for repetition in range(3):
            interpreter.set_tensor(inp["index"], value)
            interpreter.invoke()
            output = interpreter.get_tensor(out["index"])
            finite = np.isfinite(output)
            flat = output.ravel()
            bad = np.flatnonzero(~finite.ravel())
            result["cases"].append({
                "input": name,
                "repetition": repetition,
                "finite": bool(finite.all()),
                "nonfinite_count": int(bad.size),
                "first_nonfinite_indices": bad[:8].tolist(),
                "finite_min": float(flat[finite.ravel()].min()) if finite.any() else None,
                "finite_max": float(flat[finite.ravel()].max()) if finite.any() else None,
            })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([check(path) for path in args.models], indent=2))
