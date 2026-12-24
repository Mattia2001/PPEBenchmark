"""Measure repeated episode replay and resident grayscale cache before PPO."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from evaluate_sparse_flow_hybrid30 import image_paths
from flow_training_utils import EpisodeGrayCache
from hybrid_flow_env import HybridFlowReplayCore
from quality_env import REMOTE
from train_hybrid_30fps import (HERE, TRAIN_NAMES, TRAIN_ROOT, episodes,
                                 load_data)


def rss_bytes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])*1024
    raise RuntimeError("VmRSS unavailable")


def run_episode(ep, profiles, provider, seed):
    core = HybridFlowReplayCore(ep.pts_ms, ep.available, ep.decision_indices,
                                *profiles, provider, price=.07, seed=seed)
    start = time.perf_counter()
    core.reset(seed)
    count = 0
    while True:
        _, _, done, _ = core.step(REMOTE)
        count += 1
        if done:
            break
    return {"wall_seconds": time.perf_counter()-start,
            "decisions": count, "camera_frames": len(ep.pts_ms),
            "remote_arrivals": core.flow_diagnostics["remote_arrivals"]}


def main():
    pool = episodes((TRAIN_ROOT,), TRAIN_NAMES, "train")
    paths = image_paths((TRAIN_ROOT,))
    cache = EpisodeGrayCache(paths)
    _, _, local, remote = load_data()
    output = HERE / "runs" / ("flow_resource_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True, exist_ok=False)
    report = {"split": "train", "test_videos_used": [], "episodes": [],
              "rss_before_bytes": rss_bytes(), "cache_scale": .5,
              "replay_mode": "always_remote_worst_case_flow",
              "flow_step_ms": 4.02, "flow_setup_ms": .85}
    for ep in pool:
        begin = time.perf_counter()
        provider = cache.provider(ep)
        item = {"episode": ep.video_id, "load_seconds": time.perf_counter()-begin,
                "cache_bytes_cumulative": cache.nbytes,
                "rss_bytes_after_load": rss_bytes()}
        if ep is pool[0] or ep is pool[1]:
            item["repeated_replays"] = [run_episode(ep, (local, remote), provider, 101)
                                        for _ in range(3)]
        item["rss_bytes_after_replays"] = rss_bytes()
        report["episodes"].append(item)
        print("EPISODE", ep.video_id, "load_s", round(item["load_seconds"], 2),
              "cache_MiB", round(cache.nbytes/2**20, 1),
              "rss_MiB", round(item["rss_bytes_after_replays"]/2**20, 1),
              "repeat_s", [round(x["wall_seconds"], 2)
                            for x in item.get("repeated_replays", [])], flush=True)
    report["rss_final_bytes"] = rss_bytes()
    report["cache_final_bytes"] = cache.nbytes
    path = output / "resource_benchmark.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("OUTPUT", path, flush=True)


if __name__ == "__main__":
    main()
