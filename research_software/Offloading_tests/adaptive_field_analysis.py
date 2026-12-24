"""Read-only analysis of Android acquisition ZIPs (schema 10/11/12).

No model inference and no automatic ground truth. The schema-12 decision stream
describes what was visible *before* each routing decision, not predictions on
the JPEG captured at that decision.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("person", "helmet", "safety_vest", "gloves")
IMAGE_RE = re.compile(r"images/decision_[0-9]{6}\.jpg\Z")
REQUIRED = {"metadata.json", "summary.json", "frames.jsonl", "battery_samples.jsonl"}


def _jsonl(data: bytes, name: str) -> list[dict]:
    rows = []
    for number, raw in enumerate(data.splitlines(), 1):
        if raw.strip():
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{name}:{number}: JSON object expected")
            rows.append(value)
    return rows


@dataclass
class Run:
    path: Path
    sha256: str
    scenario: str
    link: str
    replicate: str
    metadata: dict
    summary: dict
    frames: list[dict]
    battery: list[dict]
    decisions: list[dict]

    @property
    def key(self) -> str:
        return f"{self.metadata['acquisitionId']}_{self.sha256[:10]}"

    @property
    def strategy(self) -> str:
        return self.metadata["configuration"]["offloadingStrategy"]

    @property
    def duration_s(self) -> float:
        return self.metadata["sessionDurationElapsedMs"] / 1000.0


def load_run(spec: dict) -> Run:
    path = Path(spec["path"]).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".zip":
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(
            name.startswith("/") or "\\" in name or ".." in Path(name).parts for name in names
        ):
            raise ValueError(f"Unsafe or duplicate ZIP members: {path}")
        missing = REQUIRED - set(names)
        if missing:
            raise ValueError(f"{path.name}: missing {sorted(missing)}")
        metadata = json.loads(archive.read("metadata.json"))
        summary = json.loads(archive.read("summary.json"))
        frames = _jsonl(archive.read("frames.jsonl"), "frames.jsonl")
        battery = _jsonl(archive.read("battery_samples.jsonl"), "battery_samples.jsonl")
        versions = {metadata.get("schemaVersion"), summary.get("schemaVersion")}
        versions.update(row.get("schemaVersion") for row in frames + battery)
        if len(versions) != 1 or next(iter(versions)) not in (10, 11, 12):
            raise ValueError(f"{path.name}: inconsistent/unsupported schemas {versions}")
        schema = metadata["schemaVersion"]
        if schema == 12:
            if "routing_decisions.jsonl" not in names:
                raise ValueError(f"{path.name}: missing schema-12 decision stream")
            decisions = _jsonl(archive.read("routing_decisions.jsonl"), "routing_decisions.jsonl")
            indexes = [row.get("sampleIndex") for row in decisions]
            if indexes != list(range(1, len(indexes) + 1)):
                raise ValueError(f"{path.name}: non-contiguous decision sample indices")
            times = [row.get("decisionElapsedNs") for row in decisions]
            if any(not isinstance(t, int) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError(f"{path.name}: invalid/non-monotonic decision times")
            for row in decisions:
                if row.get("route") not in ("LOCAL", "REMOTE"):
                    raise ValueError(f"{path.name}: invalid route at sample {row.get('sampleIndex')}")
                probability = row.get("pRemote")
                if probability is not None and (not isinstance(probability, (int, float)) or
                                                not 0 <= probability <= 1):
                    raise ValueError(f"{path.name}: invalid P(REMOTE)")
                observation = row.get("observation21")
                if observation is not None and (not isinstance(observation, list) or len(observation) != 21):
                    raise ValueError(f"{path.name}: invalid observation21")
                reference = row.get("imageReference")
                if reference is not None and (not IMAGE_RE.fullmatch(reference) or reference not in names):
                    raise ValueError(f"{path.name}: missing/unsafe image reference {reference!r}")
        else:
            decisions = []
    if metadata.get("recoveryState") != "COMPLETE":
        raise ValueError(f"{path.name}: partial/recovered acquisition is not comparable")
    if not isinstance(metadata.get("sessionDurationElapsedMs"), (int, float)) or metadata["sessionDurationElapsedMs"] <= 0:
        raise ValueError(f"{path.name}: missing positive monotonic session duration")
    if len(frames) != summary.get("attemptedFrames"):
        raise ValueError(f"{path.name}: frame/summary attempt count mismatch")
    if len({row.get("frameId") for row in frames}) != len(frames):
        raise ValueError(f"{path.name}: duplicate frameId")
    strategy = metadata["configuration"]["offloadingStrategy"]
    if strategy == "ALWAYS_LOCAL" and any(row.get("processingSegment") == "REMOTE" for row in frames):
        raise ValueError(f"{path.name}: REMOTE attempt in ALWAYS_LOCAL run")
    if strategy == "ALWAYS_OFFLOAD" and any(row.get("processingSegment") == "LOCAL" for row in frames):
        raise ValueError(f"{path.name}: LOCAL attempt in ALWAYS_OFFLOAD run")
    if metadata["schemaVersion"] == 12 and metadata["configuration"]["offloadingStrategy"] == "REINFORCEMENT_LEARNING" and not decisions:
        raise ValueError(f"{path.name}: adaptive run has no decisions")
    return Run(path, sha, str(spec["scenario"]), str(spec["link"]), str(spec["replicate"]),
               metadata, summary, frames, battery, decisions)


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else np.nan


def _quantile(values, q):
    values = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").dropna()
    return float(values.quantile(q)) if len(values) else np.nan


def frame_table(run: Run) -> pd.DataFrame:
    start = run.metadata.get("sessionStartElapsedNs")
    rows = []
    for frame in run.frames:
        trace = frame.get("timingTrace") or {}
        marks = trace.get("milestonesElapsedNs") or {}
        stages = trace.get("stageDurationsMs") or {}
        remote = frame.get("remoteInference") or {}
        context = frame.get("decisionContext") or {}
        snapshot = frame.get("metricsSnapshot") or {}
        network = snapshot.get("networkStatus") or {}
        admission = marks.get("ADMITTED")
        rows.append({
            "frameId": frame.get("frameId"), "outcome": frame.get("outcome"),
            "segment": frame.get("processingSegment"),
            "t_s": (admission-start)/1e9 if admission is not None and start is not None else np.nan,
            "publication_ms": _number(stages.get("admissionToPublication")),
            "attempt_ms": _number(frame.get("attemptDurationMs")),
            "source_age_ms": _number(context.get("sourceAdmissionAgeMs")),
            "round_trip_ms": _number(remote.get("roundTripMs")),
            "server_ms": _number(remote.get("totalServerMs")),
            "encoded_bytes": _number(remote.get("encodedBytes")),
            "response_bytes": _number(remote.get("responseBytes")),
            "lk_step_ms": _number(context.get("lkStepMs")),
            "lk_catchup_ms": _number(context.get("lkCatchupMs")),
            "network_type": network.get("networkType"),
            "vpn_active": network.get("vpnActive"),
            "cpu_pct": _number(snapshot.get("cpuUsage")),
            "ram_mib": _number(snapshot.get("ramUsage")),
            "battery_temp_c": _number(snapshot.get("batteryTemperature")),
            "thermal_headroom": _number(snapshot.get("thermalHeadroom")),
            "uplink_kbps": _number(network.get("uplinkThroughput")),
            "downlink_kbps": _number(network.get("downlinkThroughput")),
            "imageReference": frame.get("imageReference"),
        })
    return pd.DataFrame(rows)


def decision_table(run: Run) -> pd.DataFrame:
    start = run.metadata.get("sessionStartElapsedNs")
    rows = []
    for decision in run.decisions:
        observation = decision.get("observation21")
        detections = decision.get("visibleDetections")
        people = [d for d in detections or [] if d.get("className") == "person"]
        person_area = max((d.get("boxNormalized", {}).get("width", 0) *
                           d.get("boxNormalized", {}).get("height", 0) for d in people), default=np.nan)
        elapsed = decision.get("decisionElapsedNs")
        rows.append({
            "sampleIndex": decision.get("sampleIndex"),
            "t_s": (elapsed-start)/1e9 if elapsed is not None and start is not None else np.nan,
            "route": decision.get("route"), "kind": decision.get("kind"),
            "p_remote": _number(decision.get("pRemote")),
            "person_area_visible": person_area,
            "person_area_observation": _number(observation[8]) if isinstance(observation, list) and len(observation) == 21 else np.nan,
            "source_age_ms": _number(decision.get("visibleSourceAdmissionAgeMs")),
            "source_segment": decision.get("visibleSourceSegment"),
            "visible_result_available": detections is not None,
            "visible_lk_applied": decision.get("visibleLkApplied"),
            "lk_expired_total": _number(decision.get("lkExpiredResponses")),
            "capture_ms": _number(decision.get("imageCaptureMs")),
            "imageReference": decision.get("imageReference"),
        })
    return pd.DataFrame(rows)


def battery_energy(run: Run) -> tuple[float, str]:
    samples = sorted({x.get("sampleElapsedRealtimeMs"): x for x in run.battery
                      if x.get("sampleElapsedRealtimeMs") is not None}.values(),
                     key=lambda x: x["sampleElapsedRealtimeMs"])
    if len(samples) < 2:
        return np.nan, "<2 independent samples"
    if any(x.get("batteryPlugged") != 0 or x.get("batteryStatus") != 3 for x in samples):
        return np.nan, "plugged/not continuously discharging"
    t = np.array([_number(x.get("sampleElapsedRealtimeMs")) for x in samples])
    current = np.array([_number(x.get("batteryCurrentNowMicroAmps")) for x in samples])
    voltage = np.array([_number(x.get("batteryVoltageMilliVolts")) for x in samples])
    if not (np.isfinite(t).all() and np.isfinite(current).all() and np.isfinite(voltage).all()
            and (np.diff(t) > 0).all() and (voltage > 0).all() and (current <= 0).all()):
        return np.nan, "missing/invalid current, voltage or monotonic time"
    power_mw = -current * voltage / 1e6
    mwh = np.sum((power_mw[:-1] + power_mw[1:])/2 * np.diff(t)/3_600_000)
    return float(mwh), "whole-device, not idle-subtracted"


def run_metrics(run: Run, frames: pd.DataFrame, decisions: pd.DataFrame) -> dict:
    success = frames[frames.outcome == "SUCCESS"] if not frames.empty else frames
    remote = success[success.segment == "REMOTE"] if not success.empty else success
    energy, energy_note = battery_energy(run)
    config = run.metadata["configuration"]
    route_fraction = (float((decisions.route == "REMOTE").mean()) if len(decisions)
                      else (1.0 if run.strategy == "ALWAYS_OFFLOAD" else 0.0 if run.strategy == "ALWAYS_LOCAL" else np.nan))
    switches = int((decisions.route != decisions.route.shift()).sum()-1) if len(decisions) else np.nan
    return {
        "run": run.key, "scenario": run.scenario, "link": run.link, "replicate": run.replicate,
        "strategy": run.strategy, "schema": run.metadata["schemaVersion"],
        "duration_s": run.duration_s, "attempts": len(frames), "successes": len(success),
        "success_fraction": len(success)/len(frames) if len(frames) else np.nan,
        "success_fps": len(success)/run.duration_s,
        "remote_route_fraction": route_fraction, "switches": switches,
        "remote_attempts_per_min": (frames.segment == "REMOTE").sum()*60/run.duration_s if len(frames) else 0.0,
        "publication_ms_median": _quantile(success.publication_ms if len(success) else [], .5),
        "publication_ms_p95": _quantile(success.publication_ms if len(success) else [], .95),
        "remote_rtt_ms_median": _quantile(remote.round_trip_ms if len(remote) else [], .5),
        "remote_rtt_ms_p95": _quantile(remote.round_trip_ms if len(remote) else [], .95),
        "cpu_pct_median": _quantile(frames.cpu_pct if len(frames) else [], .5),
        "ram_mib_median": _quantile(frames.ram_mib if len(frames) else [], .5),
        "battery_temp_c_median": _quantile([x.get("batteryTemperature") for x in run.battery], .5),
        "thermal_headroom_median": _quantile(frames.thermal_headroom if len(frames) else [], .5),
        "uplink_kbps_median": _quantile(frames.uplink_kbps if len(frames) else [], .5),
        "downlink_kbps_median": _quantile(frames.downlink_kbps if len(frames) else [], .5),
        "visible_source_age_ms_median": _quantile(decisions.source_age_ms if len(decisions) else [], .5),
        "capture_ms_median": _quantile(decisions.capture_ms if len(decisions) else [], .5),
        "decision_images": int(decisions.imageReference.notna().sum()) if len(decisions) else 0,
        "decision_samples": len(decisions),
        "visible_lk_applied_fraction": float(decisions.visible_lk_applied.eq(True).mean()) if len(decisions) else np.nan,
        "lk_expired_last": decisions.lk_expired_total.dropna().iloc[-1] if len(decisions) and decisions.lk_expired_total.notna().any() else np.nan,
        "successful_remote_payload_mib": float(remote.encoded_bytes.sum()/2**20) if len(remote) else 0.0,
        "whole_device_mwh": energy, "energy_note": energy_note,
        "local_sha": config.get("configuredLocalModelSha256"),
        "remote_sha": config.get("remoteModelSha256"),
        "classes": ",".join(sorted(config.get("selectedPPEs") or [])),
        "fps_config": config.get("fps"), "quality_config": config.get("videoQuality"),
        "jpeg_config": config.get("compressionLevel"),
        "lk_enabled": config.get("lucasKanadeEnabled"),
        "adaptive_exploratory": config.get("adaptiveExploratory", False),
        "zip_sha256": run.sha256,
    }


def comparison_warnings(metrics: pd.DataFrame) -> list[str]:
    warnings = []
    for (scenario, link), group in metrics.groupby(["scenario", "link"]):
        for field in ("local_sha", "remote_sha", "classes", "fps_config", "quality_config",
                      "jpeg_config", "lk_enabled", "adaptive_exploratory"):
            values = set(group[field].dropna().astype(str))
            if len(values) > 1:
                warnings.append(f"{scenario}/{link}: {field} differs: {sorted(values)}")
        if group.duration_s.max() - group.duration_s.min() > 5:
            warnings.append(f"{scenario}/{link}: duration differs by >5 s")
    return warnings


def annotation_template(run: Run) -> pd.DataFrame:
    return pd.DataFrame([{
        "acquisitionId": run.metadata["acquisitionId"], "sampleIndex": row["sampleIndex"],
        "imageReference": row.get("imageReference"), "annotated": False,
        "class_name": "", "x1": "", "y1": "", "x2": "", "y2": "",
    } for row in run.decisions if row.get("imageReference")])


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0.0


def score_annotations(run: Run, annotation_csv: Path) -> pd.DataFrame:
    """Macro-F1@0.5 on *visible* boxes and manually annotated decision JPEGs."""
    with Path(annotation_csv).open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    by_sample = {}
    for row in annotations:
        if row["acquisitionId"] != run.metadata["acquisitionId"]:
            raise ValueError("Annotation acquisitionId does not match ZIP")
        index = int(row["sampleIndex"])
        by_sample.setdefault(index, []).append(row)
    decision_by_index = {row["sampleIndex"]: row for row in run.decisions}
    scores = []
    for index, rows in by_sample.items():
        if index not in decision_by_index:
            raise ValueError(f"Unknown decision sample {index}")
        if not all(str(row["annotated"]).strip().lower() in ("true", "1", "yes") for row in rows):
            continue
        decision = decision_by_index[index]
        if any(row["imageReference"] != decision.get("imageReference") for row in rows):
            raise ValueError(f"Image reference mismatch at sample {index}")
        if decision.get("visibleDetections") is None:
            continue  # No visible result is not a correct negative.
        truth = []
        for row in rows:
            name = row["class_name"].strip()
            if not name:
                continue  # Explicitly annotated all-absent image.
            if name not in CLASSES:
                raise ValueError(f"Unknown class {name!r}")
            box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError(f"Invalid normalized GT box at sample {index}")
            truth.append((name, box))
        predictions = decision["visibleDetections"]
        row_score = {"run": run.key, "sampleIndex": index,
                     "route": decision.get("visibleSourceSegment"),
                     "next_route": decision.get("route"),
                     "visible_source_age_ms": decision.get("visibleSourceAdmissionAgeMs"),
                     "visible_lk_applied": decision.get("visibleLkApplied"),
                     "imageReference": decision.get("imageReference")}
        for name in CLASSES:
            gt = [box for label, box in truth if label == name]
            pred = sorted((p for p in predictions if p.get("className") == name),
                          key=lambda p: p.get("confidence", 0), reverse=True)
            used, tp = set(), 0
            for item in pred:
                b = item["boxNormalized"]
                pb = (b["x"], b["y"], b["x"]+b["width"], b["y"]+b["height"])
                best = max(((_iou(pb, box), j) for j, box in enumerate(gt) if j not in used),
                           default=(0.0, -1))
                if best[0] >= .5:
                    used.add(best[1]); tp += 1
            fp, fn = len(pred)-tp, len(gt)-tp
            row_score[f"tp_{name}"] = tp
            row_score[f"fp_{name}"] = fp
            row_score[f"fn_{name}"] = fn
            row_score[f"f1_{name}"] = 2*tp/(2*tp+fp+fn) if gt or pred else 1.0
        row_score["macro_f1"] = np.mean([row_score[f"f1_{name}"] for name in CLASSES])
        scores.append(row_score)
    return pd.DataFrame(scores)


def image_for_decision(run: Run, sample_index: int):
    from PIL import Image
    decision = next(row for row in run.decisions if row["sampleIndex"] == sample_index)
    reference = decision.get("imageReference")
    if not reference:
        raise ValueError(f"Decision {sample_index} has no JPEG")
    with zipfile.ZipFile(run.path) as archive:
        return Image.open(io.BytesIO(archive.read(reference))).copy(), decision
