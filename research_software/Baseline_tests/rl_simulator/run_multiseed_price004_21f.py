"""Run three 21f/PRICE=.040 fits serially, with separate artifacts per seed.

Serial execution avoids competing 1+ GiB image caches and disk I/O. The
orchestrator stops on the first failure; it never evaluates validation/test.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


SEEDS = (10, 20, 30)
PRICE = .04
TIMESTEPS = 32768


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.exists() and any(p.name != "orchestrator.log" for p in root.iterdir()):
        parser.error(f"Root must contain at most orchestrator.log: {root}")
    root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "train_hybrid_flow_21f.py"
    protocol = {"experiment": "21f_price004_train_only_multiseed",
                "seeds": SEEDS, "price_per_remote_interval": PRICE,
                "timesteps_per_seed": TIMESTEPS,
                "execution": "serial; no validation/test during fit",
                "training_script": str(script),
                "one_run_per_seed": [str(root / f"seed{s}") for s in SEEDS]}
    save(root / "protocol.json", protocol)
    status = {"state": "running", "completed": [], "current_seed": None,
              "current_pid": None, "failed_seed": None}
    save(root / "status.json", status)
    for seed in SEEDS:
        run = root / f"seed{seed}"
        run.mkdir()
        status["current_seed"] = seed
        command = [sys.executable, "-u", str(script), "--run-dir", str(run),
                   "--seed", str(seed), "--price", str(PRICE),
                   "--timesteps", str(TIMESTEPS)]
        begin = time.perf_counter()
        with (run / "fit.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            status["current_pid"] = process.pid
            save(root / "status.json", status)
            print("START", "seed", seed, "PID", process.pid, "run", run,
                  flush=True)
            exit_code = process.wait()
        result_path = run / "fit_result.json"
        good = exit_code == 0 and result_path.exists()
        if good:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            good = result.get("completed_timesteps") == TIMESTEPS
        if not good:
            status.update(state="failed", failed_seed=seed, current_pid=None)
            save(root / "status.json", status)
            print("FAILED", "seed", seed, "exit", exit_code,
                  "inspect", run / "fit.log", flush=True)
            return 1
        status["completed"].append(seed)
        status["current_seed"] = status["current_pid"] = None
        save(root / "status.json", status)
        print("DONE", "seed", seed, "elapsed_s",
              round(time.perf_counter()-begin, 1), flush=True)
    status["state"] = "complete"
    save(root / "status.json", status)
    print("ALL_COMPLETE", root, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
