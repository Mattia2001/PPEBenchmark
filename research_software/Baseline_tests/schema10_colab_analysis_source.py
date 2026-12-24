# %% [markdown]
# # Schema-10 acquisition analysis — one immutable ZIP
#
# Edit `ZIP_FILENAME` in the next cell, run all cells in Google Colab, and upload
# that exact ZIP when prompted. For a ZIP already in Drive, set `ZIP_SOURCE` to
# `"drive"` and adjust `DRIVE_DIRECTORY`. The notebook accepts only schema 10;
# it never silently reinterprets older exports. The raw ZIP is read-only and
# derived files go to a separate `analysis_output` directory.
#
# Important: `admissionToPublication` measures application-result publication,
# **not** camera exposure to physical screen presentation. Failed attempts are
# counted but are not assigned zero latency. Battery energy is whole-device
# discharge only, never per-model power, and is suppressed while plugged.

# %%
ZIP_FILENAME = "REPLACE_WITH_EXPERIMENT_NAME.zip"
ZIP_SOURCE = "upload"  # "upload" or "drive"
DRIVE_DIRECTORY = "/content/drive/MyDrive/PPEBenchmark/Baseline_tests"
OUTPUT_ROOT = "/content/analysis_output"
FIRST_SUCCESS_TO_SEPARATE = 1  # Report both all-success and post-first-success statistics.
LATENCY_TARGETS_MS = (100, 150, 200)
DOWNLOAD_ANALYSIS_ZIP = True

# %% [markdown]
# ## 1. Imports and input archive
#
# Colab already provides NumPy, pandas, and Matplotlib. No package installation
# or runtime restart is needed. `PPE_ZIP_PATH`/`PPE_OUTPUT_ROOT` are optional
# local-test overrides and do not need to be set in Colab.

# %%
import collections
import hashlib
import json
import math
import os
import re
import statistics
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

if os.environ.get("PPE_ZIP_PATH"):
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

PPE_CLASSES = ("helmet", "safety_vest", "gloves", "safety_boots")
REQUIRED_FILES = {"frames.jsonl", "metadata.json", "summary.json", "battery_samples.jsonl"}

override = os.environ.get("PPE_ZIP_PATH")
if override:
    zip_path = Path(override).expanduser().resolve()
elif ZIP_SOURCE == "upload":
    from google.colab import files
    uploaded = files.upload()
    if ZIP_FILENAME not in uploaded:
        raise FileNotFoundError(f"Upload the exact file named {ZIP_FILENAME!r}; received {list(uploaded)}")
    zip_path = Path("/content", ZIP_FILENAME)
elif ZIP_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    zip_path = Path(DRIVE_DIRECTORY, ZIP_FILENAME)
else:
    raise ValueError("ZIP_SOURCE must be 'upload' or 'drive'")
if not zip_path.is_file() or zip_path.suffix.lower() != ".zip":
    raise FileNotFoundError(zip_path)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

zip_sha256 = sha256_file(zip_path)
safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", zip_path.stem)[:90]
run_key = f"{safe_stem}_{zip_sha256[:12]}"
output_root = Path(os.environ.get("PPE_OUTPUT_ROOT", OUTPUT_ROOT))
output_dir = output_root / run_key
work_dir = Path("/tmp/ppe_schema10_extracted") / run_key
output_dir.mkdir(parents=True, exist_ok=True)
work_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path) as archive:
    names = archive.namelist()
    if len(names) != len(set(names)) or any(Path(name).name != name or name in {"", ".", ".."} for name in names):
        raise ValueError("Archive has duplicate or non-flat paths; refusing unsafe extraction")
    if not REQUIRED_FILES.issubset(names):
        raise ValueError(f"Missing required schema-10 members: {sorted(REQUIRED_FILES - set(names))}")
    for name in sorted(REQUIRED_FILES):
        destination = work_dir / name
        with archive.open(name) as source, destination.open("wb") as target:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                target.write(chunk)

raw_hashes = {name: sha256_file(work_dir / name) for name in sorted(REQUIRED_FILES)}
print("Input:", zip_path)
print("ZIP SHA-256:", zip_sha256)
print("Derived output:", output_dir)

# %% [markdown]
# ## 2. Parse and validate the schema
#
# All raw rows are retained. Unknown schema versions fail immediately. Other
# inconsistencies are reported as audit findings rather than silently repaired.

# %%
def read_jsonl(path):
    result = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{line_number}: expected object")
            result.append(value)
    return result

metadata = json.loads((work_dir / "metadata.json").read_text(encoding="utf-8"))
export_summary = json.loads((work_dir / "summary.json").read_text(encoding="utf-8"))
frames = read_jsonl(work_dir / "frames.jsonl")
battery = read_jsonl(work_dir / "battery_samples.jsonl")
versions = {metadata.get("schemaVersion"), export_summary.get("schemaVersion")}
versions.update(frame.get("schemaVersion") for frame in frames)
versions.update(sample.get("schemaVersion") for sample in battery)
if versions != {10}:
    raise ValueError(f"This notebook is strictly schema 10; observed versions: {versions}")
if not frames:
    raise ValueError("No admitted attempts in frames.jsonl")

findings = []
def check(condition, code, detail, severity="ERROR"):
    if not condition:
        findings.append({"severity": severity, "code": code, "detail": str(detail)})

outcomes = collections.Counter(frame.get("outcome") for frame in frames)
check(len(frames) == export_summary.get("attemptedFrames"), "ATTEMPT_COUNT", f"rows={len(frames)}, summary={export_summary.get('attemptedFrames')}")
for outcome in ("SUCCESS", "ERROR", "TIMEOUT", "CANCELLED"):
    check(outcomes[outcome] == export_summary.get("outcomes", {}).get(outcome), "OUTCOME_COUNT", outcome)
check(outcomes["ERROR"] + outcomes["TIMEOUT"] == export_summary.get("failedFrames"),
      "FAILED_COUNT", export_summary.get("failedFrames"))
check(outcomes["CANCELLED"] == export_summary.get("cancelledFrames"),
      "CANCELLED_COUNT", export_summary.get("cancelledFrames"))
check(set(outcomes).issubset({"SUCCESS", "ERROR", "TIMEOUT", "CANCELLED"}), "UNKNOWN_OUTCOME", dict(outcomes))
check(metadata.get("recoveryState") == "COMPLETE", "PARTIAL_RECOVERY", metadata.get("recoveryState"), "WARNING")
start_ns, stop_ns = metadata.get("sessionStartElapsedNs"), metadata.get("sessionStopElapsedNs")
if metadata.get("sessionDurationElapsedMs") is not None:
    duration_ms = metadata["sessionDurationElapsedMs"]
    duration_source = "Android monotonic session timestamps"
elif metadata.get("startTime") is not None and metadata.get("finishTime") is not None:
    duration_ms = metadata["finishTime"] - metadata["startTime"]
    duration_source = "legacy wall-clock finishTime-startTime; monotonic session timestamps unavailable"
    check(False, "LEGACY_SESSION_TIMING", duration_source, "WARNING")
else:
    raise ValueError("Neither monotonic nor wall-clock session duration is available")
check(duration_ms > 0, "SESSION_DURATION", duration_ms)
if start_ns is None:
    candidates = [((frame.get("timingTrace") or {}).get("milestonesElapsedNs") or {}).get("ADMITTED") for frame in frames]
    candidates += [sample.get("sampleElapsedRealtimeMs") * 1_000_000 for sample in battery
                   if sample.get("sampleElapsedRealtimeMs") is not None]
    start_ns = min(value for value in candidates if value is not None)
if stop_ns is not None and metadata.get("sessionDurationElapsedMs") is not None:
    check(abs((stop_ns-start_ns)/1e6 - duration_ms) < 5,
          "MONOTONIC_DURATION", "session elapsed timestamps disagree")
if metadata.get("stopReason") == "DURATION_REACHED" and metadata.get("configuration", {}).get("durationSeconds"):
    configured_ms = metadata["configuration"]["durationSeconds"] * 1000
    check(abs(duration_ms - configured_ms) <= 2000,
          "DURATION_TARGET", f"configured={configured_ms}ms actual={duration_ms:.1f}ms", "WARNING")

counter_names = ("rateLimitedCallbacks", "remoteInFlightCallbacks", "otherPreAdmissionCallbacks", "attemptedFrames")
if all(isinstance(export_summary.get(name), int) for name in counter_names) and isinstance(export_summary.get("analyzerCallbacks"), int):
    accounted = sum(export_summary[name] for name in counter_names)
    check(accounted == export_summary["analyzerCallbacks"], "CALLBACK_ACCOUNTING",
          f"accounted={accounted}, callbacks={export_summary['analyzerCallbacks']}")

seen_ids = set()
published = {}
feature_versions = {((frame.get("decisionContext") or {}).get("stateFeatureVersion")) for frame in frames}
if 1 in feature_versions:
    check(False, "FEATURE_V1_NO_SCENE_AGE", "Feature version 1 has no sourceAdmissionAgeMs; do not reinterpret sourceAgeMs", "WARNING")
for index, frame in enumerate(frames):
    frame_id, outcome = frame.get("frameId"), frame.get("outcome")
    check(frame_id not in seen_ids and isinstance(frame_id, str), "FRAME_ID", f"row {index}: {frame_id}")
    seen_ids.add(frame_id)
    check(frame_id == f"frame_{index:06d}", "FRAME_SEQUENCE", f"row {index}: {frame_id}", "WARNING")
    marks = (frame.get("timingTrace") or {}).get("milestonesElapsedNs") or {}
    stages = (frame.get("timingTrace") or {}).get("stageDurationsMs") or {}
    for name, value in stages.items():
        check(value is None or (isinstance(value, (int,float)) and math.isfinite(value) and value >= 0),
              "INVALID_STAGE_DURATION", f"{frame_id}.{name}={value}")
    check(isinstance(frame.get("attemptDurationMs"), (int,float)) and frame["attemptDurationMs"] >= 0,
          "ATTEMPT_DURATION", frame_id)
    context = frame.get("decisionContext") or {}
    check(context.get("stateFeatureVersion") in (1,2), "FEATURE_VERSION",
          f"{frame_id}: {context.get('stateFeatureVersion')}")
    decision_ns, source_id = context.get("decisionElapsedNs"), context.get("sourceFrameId")
    source_pub = context.get("sourceResultPublishedElapsedNs")
    source_admitted = context.get("sourceAdmittedElapsedNs")
    if source_pub is not None and decision_ns is not None:
        check(source_pub <= decision_ns, "CAUSAL_TIME", frame_id)
        if context.get("sourceAgeMs") is not None:
            check(abs((decision_ns-source_pub)/1e6 - context["sourceAgeMs"]) < .02,
                  "SOURCE_RESULT_AGE", frame_id)
    if source_admitted is not None and decision_ns is not None and context.get("sourceAdmissionAgeMs") is not None:
        check(abs((decision_ns-source_admitted)/1e6 - context["sourceAdmissionAgeMs"]) < .02,
              "SOURCE_ADMISSION_AGE", frame_id)
        check(source_admitted <= source_pub <= decision_ns if source_pub is not None else False,
              "SOURCE_TIME_ORDER", frame_id)
    if context.get("observationAvailable"):
        check(source_id in published, "SOURCE_NOT_PRIOR_SUCCESS", frame_id)
        check(context.get("observationMissingReason") is None, "AVAILABLE_WITH_MISSING_REASON", frame_id)
        if source_id in published:
            earlier = published[source_id]
            # QualityStateTracker publishes between PIPELINE_COMPLETE and the
            # later RESULT_PUBLISHED UI milestone, not exactly at either mark.
            check(earlier["pipelineNs"] <= source_pub <= earlier["publishedNs"],
                  "SOURCE_PUBLICATION_OUTSIDE_WINDOW", frame_id)
            if context.get("stateFeatureVersion") == 2:
                check(source_admitted == earlier["admittedNs"], "SOURCE_ADMISSION_MISMATCH", frame_id)
            check(context.get("sourcePersons") == earlier["personQuality"], "SOURCE_PERSON_SNAPSHOT", frame_id)
    else:
        check(context.get("observationMissingReason") is not None, "MISSING_REASON", frame_id)
        check(context.get("sourcePersons") is None, "STALE_FEATURE_LEAK", frame_id)

    result = frame.get("detectionResult")
    if outcome == "SUCCESS":
        check(frame.get("failure") is None, "SUCCESS_WITH_FAILURE", frame_id)
        check(isinstance(result, dict), "SUCCESS_WITHOUT_RESULT", frame_id)
        check(marks.get("RESULT_PUBLISHED") is not None and marks.get("PIPELINE_COMPLETE") is not None
              and marks.get("ADMITTED") is not None,
              "SUCCESS_TIMESTAMPS", frame_id)
        check(stages.get("admissionToPublication") is not None, "SUCCESS_E2E", frame_id)
        if isinstance(result, dict):
            raw = result.get("postNmsDetections")
            complete = result.get("postNmsComplete")
            check(isinstance(raw, list), "MISSING_POST_NMS", frame_id)
            check(complete is True, "INCOMPLETE_POST_NMS", frame_id, "WARNING")
            if isinstance(raw, list):
                ids = [item.get("detectionId") for item in raw]
                check(len(ids) == len(set(ids)), "DUPLICATE_DETECTION_ID", frame_id)
                persons = [item for item in raw if item.get("className") == "person"]
                if complete:
                    check(len(persons) == result.get("personCount") == len(result.get("personQuality") or []),
                          "PERSON_COUNT", frame_id)
                geometry = result.get("modelInputGeometry") or {}
                for item in raw:
                    box = item.get("boxNormalized") or {}
                    try:
                        x, y, width, height = (float(box[key]) for key in ("x","y","width","height"))
                        valid_box = all(math.isfinite(v) for v in (x,y,width,height)) and \
                            width > 0 and height > 0 and x >= -.002 and y >= -.002 and \
                            x + width <= 1.002 and y + height <= 1.002
                    except (KeyError, TypeError, ValueError):
                        valid_box = False
                    check(valid_box, "INVALID_DETECTION_BOX", f"{frame_id}:{item.get('detectionId')}")
                    if valid_box and geometry:
                        model_box = item.get("boxModelPixels") or {}
                        try:
                            expected = {"x": geometry["paddingX"] + x*result["frameWidth"]*geometry["scaleX"],
                                        "y": geometry["paddingY"] + y*result["frameHeight"]*geometry["scaleY"],
                                        "width": width*result["frameWidth"]*geometry["scaleX"],
                                        "height": height*result["frameHeight"]*geometry["scaleY"]}
                            valid_transform = all(isinstance(model_box.get(key), (int,float)) and
                                                  abs(model_box[key]-value) < .03 for key,value in expected.items())
                        except (KeyError, TypeError, ValueError):
                            valid_transform = False
                        check(valid_transform, "MODEL_BOX_TRANSFORM",
                              f"{frame_id}:{item.get('detectionId')}")
                raw_person_boxes = {item.get("detectionId"): item.get("boxNormalized") for item in persons}
                for person in result.get("personQuality") or []:
                    box = raw_person_boxes.get(person.get("personId"))
                    check(box is not None, "PERSON_WITHOUT_RAW_DETECTION", frame_id)
                    if box and box.get("height", 0) > 0:
                        expected_area = box["width"]*box["height"]
                        expected_aspect = (box["width"]*result["frameWidth"]) / (box["height"]*result["frameHeight"])
                        check(person.get("personAreaFraction") is not None and
                              abs(person["personAreaFraction"]-expected_area) < 1e-4,
                              "PERSON_AREA", frame_id)
                        check(person.get("personAspectRatioPixels") is not None and
                              abs(person["personAspectRatioPixels"]-expected_aspect) < 1e-4,
                              "PERSON_ASPECT", frame_id)
                    elif box:
                        check(False, "PERSON_ASPECT", f"{frame_id}: zero-height person box")
                    check(set((person.get("ppeByClass") or {}).keys()) == set(PPE_CLASSES),
                          "PPE_CLASS_FEATURES", frame_id)
                    check(set((person.get("temporalByClass") or {}).keys()) == set(PPE_CLASSES),
                          "TEMPORAL_CLASS_FEATURES", frame_id)
            check(isinstance(result.get("modelInputGeometry"), dict), "MODEL_GEOMETRY", frame_id)
        if frame.get("processingSegment") == "REMOTE":
            remote = frame.get("remoteInference") or {}
            conf = metadata.get("configuration", {})
            for name, expected in (("modelId", conf.get("remoteModelId")),
                                   ("modelVersion", conf.get("remoteModelVersion")),
                                   ("modelSha256", conf.get("remoteModelSha256"))):
                check(remote.get(name) == expected, "REMOTE_IDENTITY", f"{frame_id}.{name}")
            if remote.get("roundTripMs") is not None and remote.get("totalServerMs") is not None:
                check(remote["roundTripMs"] + 1 >= remote["totalServerMs"], "SERVER_EXCEEDS_RTT", frame_id)
        elif frame.get("processingSegment") == "LOCAL":
            local = (result or {}).get("localExecution") or {}
            requested = local.get("requested")
            check(requested == local.get("configuredBackend"), "ACCELERATOR_MISMATCH", frame_id, "WARNING")
            check(local.get("fallbackReason") is None, "ACCELERATOR_FALLBACK", frame_id, "WARNING")
            check(local.get("modelSha256") == metadata.get("configuration", {}).get("localModelSha256"),
                  "LOCAL_MODEL_HASH", frame_id)
        else:
            check(False, "UNKNOWN_SEGMENT", frame_id)
        published[frame_id] = {"pipelineNs": marks.get("PIPELINE_COMPLETE"),
                               "publishedNs": marks.get("RESULT_PUBLISHED"),
                               "admittedNs": marks.get("ADMITTED"),
                               "personQuality": (result or {}).get("personQuality")}
    else:
        check(result is None, "FAILED_HAS_DETECTION", frame_id)
        check(frame.get("failure") is not None, "FAILED_WITHOUT_REASON", frame_id)
        check(frame.get("inferenceTime") is None, "FAILED_HAS_INFERENCE_TIME", frame_id)

battery_times = [sample.get("sampleElapsedRealtimeMs") for sample in battery]
check(len(battery_times) == len(set(battery_times)), "DUPLICATE_BATTERY_SAMPLE", "sampleElapsedRealtimeMs", "WARNING")
check(all(a <= b for a,b in zip(battery_times,battery_times[1:])), "BATTERY_TIME_ORDER", "battery_samples.jsonl", "WARNING")
audit_table = pd.DataFrame(findings, columns=["severity", "code", "detail"])
print("Acquisition:", metadata.get("acquisitionId"), "| attempts:", len(frames), "| outcomes:", dict(outcomes))
print("Audit:", "PASS" if not findings else ("FAIL" if "ERROR" in set(a["severity"] for a in findings) else "WARN"))
display(audit_table.groupby(["severity", "code"]).size().rename("n").reset_index() if not audit_table.empty else pd.DataFrame({"status": ["No findings"]}))

# %% [markdown]
# ## 3. Frame, stage, detection, person, and battery tables
#
# `frames_table.csv` has one row per *admitted* attempt, including failures.
# `stage_table.csv` is long-form and retains null/missingness. Per-person rows
# preserve class-specific counts and temporal indicators. CameraX-internal
# drops are unobservable; callback skips are aggregate session counters only.

# %%
frame_rows, stage_rows, detection_rows, person_rows = [], [], [], []
for index, frame in enumerate(frames):
    trace = frame.get("timingTrace") or {}
    marks, stages = trace.get("milestonesElapsedNs") or {}, trace.get("stageDurationsMs") or {}
    snapshot = frame.get("metricsSnapshot") or {}
    network = snapshot.get("networkStatus") or {}
    context = frame.get("decisionContext") or {}
    remote = frame.get("remoteInference") or {}
    result = frame.get("detectionResult") or {}
    local = result.get("localExecution") or {}
    admitted_ns = marks.get("ADMITTED")
    row = {
        "frame_index": index, "frameId": frame.get("frameId"), "outcome": frame.get("outcome"),
        "segment": frame.get("processingSegment"),
        "elapsed_s": ((admitted_ns - start_ns)/1e9 if admitted_ns is not None and start_ns is not None else np.nan),
        "attemptDurationMs": frame.get("attemptDurationMs"),
        "e2ePublicationMs": stages.get("admissionToPublication"),
        "inferenceTimeLegacyMs": frame.get("inferenceTime"),
        "failureStage": (frame.get("failure") or {}).get("stage"),
        "failureCode": (frame.get("failure") or {}).get("code"),
        "sourceAgeMs": context.get("sourceAgeMs"),
        "sourceAdmissionAgeMs": context.get("sourceAdmissionAgeMs"),
        "observationAvailable": context.get("observationAvailable"),
        "observationMissingReason": context.get("observationMissingReason"),
        "personCount": result.get("personCount"),
        "postNmsComplete": result.get("postNmsComplete"),
        "postNmsCount": len(result["postNmsDetections"]) if isinstance(result.get("postNmsDetections"), list) else np.nan,
        "requestedAccelerator": local.get("requested"),
        "configuredBackend": local.get("configuredBackend"),
        "fallbackReason": local.get("fallbackReason"),
        "placementVerified": local.get("acceleratorPlacementVerified"),
        "cpuUsagePct": snapshot.get("cpuUsage"), "ramUsageMiB": snapshot.get("ramUsage"),
        "metricsSampleElapsedMs": snapshot.get("sampleElapsedRealtimeMs"),
        "batteryLevelPct": snapshot.get("batteryLevel"),
        "batteryTemperatureC": snapshot.get("batteryTemperature"),
        "batteryCurrentNowMicroAmps": snapshot.get("batteryCurrentNowMicroAmps"),
        "batteryVoltageMilliVolts": snapshot.get("batteryVoltageMilliVolts"),
        "batteryPlugged": snapshot.get("batteryPlugged"),
        "thermalStatus": snapshot.get("thermalStatus"),
        "thermalHeadroom": snapshot.get("thermalHeadroom"),
        "networkType": network.get("networkType"), "vpnActive": network.get("vpnActive"),
        "signalStrength": network.get("signalStrength"),
        "signalStrengthSource": network.get("signalStrengthSource"),
        "uplinkThroughputKbps": network.get("uplinkThroughput"),
        "downlinkThroughputKbps": network.get("downlinkThroughput"),
        "estimatedUplinkKbps": network.get("estimatedUplinkKbps"),
        "estimatedDownlinkKbps": network.get("estimatedDownlinkKbps"),
        "throughputSampleIntervalMs": network.get("throughputSampleIntervalMs"),
        "uidTxBytes": network.get("uidTxBytes"), "uidRxBytes": network.get("uidRxBytes"),
        "encodedBytes": remote.get("encodedBytes"), "responseBytes": remote.get("responseBytes"),
    }
    for key in ("encodeMs", "roundTripMs", "transportAndApiOverheadMs", "queueMs", "decodeMs",
                "preprocessMs", "inferenceMs", "postprocessMs", "totalServerMs"):
        row["remote_"+key] = remote.get(key)
    frame_rows.append(row)
    for stage_name, value in stages.items():
        stage_rows.append({"frameId": frame.get("frameId"), "frame_index": index,
                           "elapsed_s": row["elapsed_s"], "outcome": frame.get("outcome"),
                           "segment": frame.get("processingSegment"), "stage": stage_name, "ms": value})
    for det in result.get("postNmsDetections") or []:
        box = det.get("boxNormalized") or {}
        model_box = det.get("boxModelPixels") or {}
        detection_rows.append({"frameId": frame.get("frameId"), "elapsed_s": row["elapsed_s"],
                               "detectionId": det.get("detectionId"), "className": det.get("className"),
                               "confidence": det.get("confidence"), "associatedPersonId": det.get("associatedPersonId"),
                               "x": box.get("x"), "y": box.get("y"), "width": box.get("width"),
                               "height": box.get("height"),
                               "boxAreaFraction": box.get("width", 0)*box.get("height", 0),
                               "modelBoxAreaPx2": model_box.get("width", 0)*model_box.get("height", 0)})
    for person in result.get("personQuality") or []:
        base = {"frameId": frame.get("frameId"), "elapsed_s": row["elapsed_s"],
                "personId": person.get("personId"), "trackId": person.get("trackId"),
                "trackStatus": person.get("trackStatus"), "trackAgeMs": person.get("trackAgeMs"),
                "personAreaFraction": person.get("personAreaFraction"),
                "personAspectRatioPixels": person.get("personAspectRatioPixels"),
                "touchesEdge": any((person.get("personTouchesFrameEdge") or {}).values())}
        for cls in PPE_CLASSES:
            features = (person.get("ppeByClass") or {}).get(cls) or {}
            temporal = (person.get("temporalByClass") or {}).get(cls) or {}
            person_rows.append({**base, "ppeClass": cls,
                                "detectedCount": features.get("detectedCount"),
                                "maxConfidence": features.get("maxConfidence"),
                                "minBoxAreaModelPx2": features.get("minBoxAreaModelPx2"),
                                "medianBoxAreaModelPx2": features.get("medianBoxAreaModelPx2"),
                                "minAreaRatioToPerson": features.get("minAreaRatioToPerson"),
                                "confidenceVariance": temporal.get("confidenceVariance"),
                                "presenceRate": temporal.get("presenceRate"),
                                "disappearanceEvents": temporal.get("disappearanceEvents"),
                                "msSinceLastSeen": temporal.get("msSinceLastSeen"),
                                "eligibleObservations": temporal.get("eligibleObservations"),
                                "validConfidenceSamples": temporal.get("validConfidenceSamples")})

frame_df = pd.DataFrame(frame_rows)
stage_df = pd.DataFrame(stage_rows)
detection_df = pd.DataFrame(detection_rows)
person_df = pd.DataFrame(person_rows)
battery_df = pd.DataFrame(battery).drop_duplicates(subset=["sampleElapsedRealtimeMs"])
if not battery_df.empty:
    battery_df["elapsed_s"] = (pd.to_numeric(battery_df["sampleElapsedRealtimeMs"], errors="coerce") - start_ns/1e6)/1000
for name, table in (("frames_table", frame_df), ("stage_table", stage_df),
                    ("detections_table", detection_df), ("person_class_table", person_df),
                    ("battery_samples_table", battery_df), ("audit_findings", audit_table)):
    table.to_csv(output_dir / f"{name}.csv", index=False)
print("Tables:", {"frames": len(frame_df), "stages": len(stage_df), "detections": len(detection_df),
                  "person-class": len(person_df), "battery": len(battery_df)})
display(frame_df.head())

# %% [markdown]
# ## 4. Outcome, latency and stage summaries
#
# The full session denominator includes all admitted attempts. Latency
# quantiles and deadline rates use successful attempts only; failures remain
# explicit in `outcomes` and `failureCode`. The first successful inference is
# also separated to expose residual cold-start effects. These are descriptive
# within-run statistics, not independent experimental replicates.

# %%
def describe(values):
    series = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf,-np.inf], np.nan).dropna()
    if series.empty:
        return {"n": 0, "mean": None, "median": None, "std": None, "iqr": None,
                "p95": None, "p99": None, "min": None, "max": None}
    q = series.quantile([.25,.5,.75,.95,.99])
    return {"n": int(len(series)), "mean": float(series.mean()), "median": float(q[.5]),
            "std": float(series.std(ddof=1)) if len(series)>1 else None,
            "iqr": float(q[.75]-q[.25]), "p95": float(q[.95]), "p99": float(q[.99]),
            "min": float(series.min()), "max": float(series.max())}

success_df = frame_df.loc[frame_df.outcome == "SUCCESS"].copy()
steady_df = success_df.iloc[FIRST_SUCCESS_TO_SEPARATE:].copy()
duration_s = duration_ms / 1000
if export_summary.get("averageFps") is not None:
    check(abs(export_summary["averageFps"] - len(success_df)/duration_s) < .02,
          "FPS_SUMMARY", "summary FPS differs from successes / full session duration", "WARNING")
if export_summary.get("averageLatency") is not None and not success_df.empty:
    check(abs(export_summary["averageLatency"] - success_df["inferenceTimeLegacyMs"].mean()) < 2,
          "LATENCY_SUMMARY", "summary averageLatency differs from legacy successful inferenceTime", "WARNING")
latency_all = describe(success_df["e2ePublicationMs"])
latency_steady = describe(steady_df["e2ePublicationMs"])
deadline_rates = {str(target): (float((success_df["e2ePublicationMs"] <= target).mean()) if len(success_df) else None)
                  for target in LATENCY_TARGETS_MS}
stage_records = []
for (segment, outcome, stage), group in stage_df.groupby(["segment","outcome","stage"], dropna=False):
    stats = describe(group.ms)
    stage_records.append({"segment": segment, "outcome": outcome, "stage": stage,
                          "coverage": stats["n"] / len(frame_df.loc[(frame_df.segment == segment) & (frame_df.outcome == outcome)]),
                          **stats})
stage_summary_df = pd.DataFrame(stage_records)
stage_summary_df.to_csv(output_dir / "stage_summary.csv", index=False)

remote_stage_df = pd.DataFrame([
    {"metric": field, **describe(success_df[field])} for field in success_df.columns if field.startswith("remote_")
])
remote_stage_df.to_csv(output_dir / "remote_stage_summary.csv", index=False)
resource_fields = ("cpuUsagePct", "ramUsageMiB", "batteryLevelPct", "batteryTemperatureC",
                   "thermalHeadroom", "signalStrength", "uplinkThroughputKbps", "downlinkThroughputKbps",
                   "estimatedUplinkKbps", "estimatedDownlinkKbps", "encodedBytes", "responseBytes")
resource_summary_df = pd.DataFrame([{"metric": field, **describe(frame_df[field])} for field in resource_fields])
resource_summary_df.to_csv(output_dir / "frame_snapshot_summary.csv", index=False)
outcome_df = pd.DataFrame([{"outcome": key, "count": outcomes[key], "fraction_of_attempts": outcomes[key]/len(frames)}
                           for key in ("SUCCESS","ERROR","TIMEOUT","CANCELLED")])
outcome_df.to_csv(output_dir / "outcomes.csv", index=False)

print(f"Session: {duration_s:.1f}s | success FPS: {len(success_df)/duration_s:.3f} | "
      f"attempt rate: {len(frame_df)/duration_s:.3f}/s")
display(outcome_df)
display(pd.DataFrame([{"subset": "all successful", **latency_all},
                      {"subset": f"after first {FIRST_SUCCESS_TO_SEPARATE} success(es)", **latency_steady}]))
display(stage_summary_df.loc[(stage_summary_df.outcome == "SUCCESS") & (stage_summary_df.n > 0),
                             ["segment","stage","n","coverage","median","p95","max"]])
if (frame_df.segment == "REMOTE").any():
    display(remote_stage_df.loc[remote_stage_df.n > 0, ["metric","n","median","p95","max"]])

# %% [markdown]
# ## 5. Battery, thermal, network and quality-state coverage
#
# Current × voltage is integrated only when *every* independent battery
# sample is unplugged and reports discharging. This estimates whole-device
# energy, including display, camera, radio and OS; it is not accelerator power.
# The approximately 1 Hz battery sidecar is used instead of repeated frame
# snapshots. No energy is inferred from battery percentage or design capacity.

# %%
energy = {"status": "NOT_ESTIMATED", "reason": None, "wholeDeviceMWh": None,
          "meanWholeDeviceW": None, "wholeDeviceMWhPerSuccess": None,
          "chargeCounterDeltaMah": None, "integratedCurrentMah": None}
if len(battery_df) < 2:
    energy["reason"] = "Fewer than two independent battery samples"
elif not (battery_df["batteryPlugged"].eq(0).all() and battery_df["batteryStatus"].eq(3).all()):
    energy["reason"] = "Phone plugged in or battery not continuously discharging"
else:
    sample = battery_df.sort_values("sampleElapsedRealtimeMs")
    t = pd.to_numeric(sample.sampleElapsedRealtimeMs, errors="coerce").to_numpy(dtype=float)
    current = pd.to_numeric(sample.batteryCurrentNowMicroAmps, errors="coerce").to_numpy(dtype=float)
    voltage = pd.to_numeric(sample.batteryVoltageMilliVolts, errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(t).all() and np.isfinite(current).all() and np.isfinite(voltage).all()
            and np.all(np.diff(t)>0) and np.all(voltage>0)):
        energy["reason"] = "Current, voltage or monotonic sample time missing/invalid"
    else:
        dt_h = np.diff(t) / 3_600_000
        power_mw = -current * voltage / 1_000_000
        charge_ua = -current
        energy_mwh = float(np.sum((power_mw[:-1]+power_mw[1:])/2 * dt_h))
        charge_mah = float(np.sum((charge_ua[:-1]+charge_ua[1:])/2 * dt_h / 1000))
        counter = pd.to_numeric(sample.batteryChargeCounterMicroAmpHours, errors="coerce")
        counter_delta = float((counter.iloc[0]-counter.iloc[-1])/1000) if counter.notna().all() else None
        energy.update({"status": "ESTIMATED", "reason": "Whole device; not idle-subtracted",
                       "wholeDeviceMWh": energy_mwh,
                       "meanWholeDeviceW": energy_mwh / ((t[-1]-t[0])/3_600_000) / 1000,
                       "wholeDeviceMWhPerSuccess": energy_mwh/len(success_df) if len(success_df) else None,
                       "chargeCounterDeltaMah": counter_delta, "integratedCurrentMah": charge_mah})
        if max(np.diff(t)) > 5000:
            check(False, "BATTERY_SAMPLE_GAP", f"Maximum gap {max(np.diff(t)):.0f} ms", "WARNING")
        if energy_mwh <= 0:
            check(False, "NONPOSITIVE_ENERGY", f"Integrated {energy_mwh:.3f} mWh", "WARNING")

if export_summary.get("totalUplinkData") is not None and success_df["encodedBytes"].notna().any():
    check(abs(success_df["encodedBytes"].sum()-export_summary["totalUplinkData"]) < 1,
          "SUCCESS_PAYLOAD_TOTAL", "summary uplink differs from successful encoded JPEG total")
if export_summary.get("totalDownlinkData") is not None and success_df["responseBytes"].notna().any():
    check(abs(success_df["responseBytes"].sum()-export_summary["totalDownlinkData"]) < 1,
          "SUCCESS_RESPONSE_TOTAL", "summary downlink differs from successful response total")

quality_coverage = {
    "successfulFrames": len(success_df),
    "postNmsCompleteFrames": int(success_df["postNmsComplete"].eq(True).sum()),
    "personFrames": int(success_df["personCount"].fillna(0).gt(0).sum()),
    "framesWithPpeDetection": len(set(detection_df.loc[detection_df.className.isin(PPE_CLASSES), "frameId"])) if not detection_df.empty else 0,
    "causalObservationAvailable": int(frame_df.observationAvailable.eq(True).sum()),
    "staleObservationAttempts": int(frame_df.observationMissingReason.eq("STALE").sum()),
    "sourceAdmissionAgeCoverage": int(frame_df.sourceAdmissionAgeMs.notna().sum()),
}
if not person_df.empty:
    quality_coverage["personClassRowsWithVariance"] = int(person_df.confidenceVariance.notna().sum())
    quality_coverage["personClassRowsWithNonzeroPpe"] = int(person_df.detectedCount.fillna(0).gt(0).sum())
network_mix = frame_df.groupby(["networkType","vpnActive"], dropna=False).size().rename("attempts").reset_index()
failure_mix = frame_df.loc[frame_df.outcome != "SUCCESS"].groupby(["outcome","failureStage","failureCode"], dropna=False).size().rename("attempts").reset_index()
quality_class_df = (detection_df.groupby("className").agg(detections=("confidence","size"),
                    medianConfidence=("confidence","median"), medianModelBoxAreaPx2=("modelBoxAreaPx2","median")).reset_index()
                    if not detection_df.empty else pd.DataFrame(columns=["className","detections","medianConfidence","medianModelBoxAreaPx2"]))
for name, table in (("network_mix", network_mix), ("failure_mix", failure_mix), ("quality_class_summary", quality_class_df)):
    table.to_csv(output_dir / f"{name}.csv", index=False)
print("Energy:", energy)
print("Quality coverage:", quality_coverage)
print("Frame-attached telemetry summaries are descriptive; repeated sensor samples are not independent observations.")
display(network_mix)
display(failure_mix)
display(quality_class_df)

# %% [markdown]
# ## 6. Diagnostic figures
#
# Figures use Android monotonic time since session start. The stage chart shows
# marginal medians and must not be added to reconstruct E2E, especially because
# some stages overlap or nest. A line joining sparse results is visualization,
# not a claim that the unobserved intervals have those latencies.

# %%
def savefig(name):
    plt.tight_layout()
    plt.savefig(output_dir / name, dpi=160, bbox_inches="tight")
    if not os.environ.get("PPE_ZIP_PATH"):
        plt.show()
    plt.close()

fig, ax = plt.subplots(figsize=(11, 4))
colors = {"SUCCESS":"#2a9d8f", "TIMEOUT":"#e76f51", "ERROR":"#c1121f", "CANCELLED":"#777777"}
for outcome in ("SUCCESS","TIMEOUT","ERROR","CANCELLED"):
    sub = frame_df.loc[frame_df.outcome == outcome]
    if not sub.empty:
        ax.scatter(sub.elapsed_s, sub.attemptDurationMs, s=14, alpha=.75, label=f"{outcome} ({len(sub)})", color=colors[outcome])
ax.set(xlabel="Seconds since measured session start", ylabel="Terminal attempt duration (ms)", title="Every admitted attempt, including failures")
ax.legend()
savefig("01_attempt_timeline.png")

if not success_df.empty:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(success_df.elapsed_s, success_df.e2ePublicationMs, s=13, alpha=.7, color="#264653")
    for target in LATENCY_TARGETS_MS:
        ax.axhline(target, linestyle="--", linewidth=.8, label=f"{target} ms")
    ax.set(xlabel="Seconds since measured session start", ylabel="Admission → result publication (ms)", title="Successful-frame E2E latency")
    ax.legend()
    savefig("02_success_e2e_timeline.png")

    # An ECDF makes the deadline-pass fraction readable without hiding tails
    # behind a mean or the density of the timeline scatter plot.
    latency_sorted = np.sort(success_df.e2ePublicationMs.dropna().to_numpy(dtype=float))
    if len(latency_sorted):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.step(latency_sorted, np.arange(1, len(latency_sorted)+1)/len(latency_sorted), where="post", color="#264653")
        for target in LATENCY_TARGETS_MS:
            ax.axvline(target, linestyle="--", linewidth=.8, label=f"{target} ms")
        ax.set(xlabel="Admission → result publication (ms)", ylabel="Fraction of successful frames ≤ latency",
               title="E2E latency ECDF (failures excluded; see outcomes)", ylim=(0, 1.01))
        ax.legend()
        savefig("10_success_e2e_ecdf.png")

    # Non-overlapping bins reveal drift while preserving each bin's sample size.
    time_bins = np.floor(frame_df.elapsed_s / 60).astype(int)
    minute_rows = []
    for minute, group in frame_df.groupby(time_bins):
        successful = group.loc[group.outcome == "SUCCESS", "e2ePublicationMs"].dropna()
        bin_duration_s = min(60.0, duration_s - 60.0*int(minute))
        minute_rows.append({"minute": int(minute), "binDurationS": bin_duration_s,
                            "attempts": len(group), "successes": len(successful),
                            "successFps": len(successful)/bin_duration_s if bin_duration_s > 0 else np.nan,
                            "e2eMedianMs": successful.median() if len(successful) else np.nan,
                            "e2eP95Ms": successful.quantile(.95) if len(successful) else np.nan})
    minute_df = pd.DataFrame(minute_rows)
    minute_df.to_csv(output_dir / "minute_bins.csv", index=False)
    if len(minute_df) > 1:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        axes[0].plot(minute_df.minute, minute_df.e2eMedianMs, marker="o", label="Median")
        axes[0].plot(minute_df.minute, minute_df.e2eP95Ms, marker="o", label="P95")
        axes[0].set(ylabel="Successful E2E (ms)", title="Minute bins: latency drift and delivered frame rate")
        axes[0].legend()
        axes[1].bar(minute_df.minute, minute_df.successFps, color="#2a9d8f")
        axes[1].set(xlabel="Minute since measured session start", ylabel="Successful frames / s")
        savefig("11_minute_latency_fps.png")

preferred = (["localDispatchToPreprocess", "localPreprocess", "localInvoke", "localPostprocess", "localAssociation"]
             if metadata.get("configuration", {}).get("executionTarget") == "LOCAL"
             else ["admissionToJpegEncodeEnd", "multipartBuild", "httpRequestResponse", "responseParse", "pipelineToPublication"])
plot_stages = stage_summary_df.loc[(stage_summary_df.outcome == "SUCCESS") & stage_summary_df.stage.isin(preferred) & (stage_summary_df.n > 0)].copy()
if not plot_stages.empty:
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_stages.set_index("stage").reindex(preferred).dropna(subset=["median"])["median"].plot.barh(ax=ax, color="#457b9d")
    ax.set(xlabel="Median duration (ms; stages may overlap)", ylabel="", title="Selected stage medians")
    savefig("03_stage_medians.png")

fig, ax = plt.subplots(figsize=(11, 4))
if not battery_df.empty:
    ax.plot(battery_df.elapsed_s, battery_df.batteryTemperature, label="Battery temperature (°C)", color="#d62828")
ax.set(xlabel="Seconds since measured session start", ylabel="Battery temperature (°C)", title="Independent battery stream")
ax2 = ax.twinx()
if not battery_df.empty:
    ax2.plot(battery_df.elapsed_s, battery_df.batteryChargeCounterMicroAmpHours/1000,
             label="Remaining charge (mAh)", color="#1d3557", alpha=.7)
ax2.set_ylabel("Remaining charge (mAh)")
savefig("04_battery_temperature_charge.png")

if not person_df.empty:
    one_per_person = person_df.drop_duplicates(subset=["frameId","personId"])
    fig, ax = plt.subplots(figsize=(11, 4))
    for track, group in one_per_person.groupby("trackId", dropna=False):
        ax.scatter(group.elapsed_s, group.personAreaFraction, s=12, label=str(track), alpha=.65)
    ax.set(xlabel="Seconds since measured session start", ylabel="Person box area / frame area", title="Geometric scale proxy (not metric distance)")
    if one_per_person.trackId.nunique(dropna=False) <= 10:
        ax.legend()
    savefig("05_person_scale.png")

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ax, field, unit, color in zip(
        axes, ("cpuUsagePct", "ramUsageMiB", "thermalHeadroom"),
        ("Process CPU (%)", "Java heap (MiB)", "Thermal headroom (device units)"),
        ("#457b9d", "#2a9d8f", "#e9c46a")):
    ax.scatter(frame_df.elapsed_s, frame_df[field], s=6, alpha=.45, color=color)
    ax.set_ylabel(unit)
axes[-1].set_xlabel("Seconds since measured session start")
axes[0].set_title("Frame-attached resource snapshots (may repeat 1 Hz samples)")
savefig("06_resources_thermal.png")

if (frame_df.segment == "REMOTE").any() and not success_df.empty:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].scatter(success_df.elapsed_s, success_df.remote_roundTripMs, s=12, alpha=.65,
                    label="Phone HTTP round-trip", color="#e76f51")
    axes[0].scatter(success_df.elapsed_s, success_df.remote_totalServerMs, s=12, alpha=.65,
                    label="Server residence", color="#264653")
    axes[0].set_ylabel("Duration (ms)")
    axes[0].legend()
    axes[1].scatter(success_df.elapsed_s, success_df.encodedBytes/1024, s=12, alpha=.65,
                    label="JPEG payload", color="#2a9d8f")
    axes[1].set(xlabel="Seconds since measured session start", ylabel="Encoded JPEG (KiB)")
    axes[0].set_title("Successful remote attempts only; failures are in outcome timeline")
    savefig("07_remote_transport_payload.png")

if not detection_df.empty:
    fig, ax = plt.subplots(figsize=(11, 4))
    for cls, group in detection_df.groupby("className"):
        ax.scatter(group.elapsed_s, group.confidence, s=8, alpha=.5, label=cls)
    ax.set(xlabel="Seconds since measured session start", ylabel="Post-NMS confidence", title="Raw detections by class (no missing-as-zero)")
    ax.legend()
    savefig("08_detection_confidence.png")

if not person_df.empty and person_df["detectedCount"].fillna(0).gt(0).any():
    fig, ax = plt.subplots(figsize=(11, 4))
    for cls, group in person_df.groupby("ppeClass"):
        present = group.loc[group.detectedCount.fillna(0).gt(0)]
        ax.scatter(present.elapsed_s, present.maxConfidence, s=9, alpha=.6, label=cls)
    ax.set(xlabel="Seconds since measured session start", ylabel="Associated PPE max confidence", title="Per-person PPE evidence (missing detections omitted)")
    ax.legend()
    savefig("09_associated_ppe_confidence.png")

# %% [markdown]
# ## 7. Reproducible output and interpretation guardrails
#
# `report.json` and the CSVs/PNGs are derived artifacts. Keep the original ZIP
# and its SHA-256. One notebook run is one observational unit; frame-level
# quantiles do not create independent repetitions. Do not call missing PPE a
# violation without a ground-truth annotation. A running phone preview and the
# START/END flashes are outside physical-display timing calibration.

# %%
audit_table = pd.DataFrame(findings, columns=["severity","code","detail"])
audit_table.to_csv(output_dir / "audit_findings.csv", index=False)
report = {
    "analysisVersion": "schema10-single-zip-v1",
    "generatedUtc": datetime.now(timezone.utc).isoformat(),
    "inputZipName": zip_path.name,
    "inputZipSha256": zip_sha256,
    "rawMemberSha256": raw_hashes,
    "acquisitionId": metadata.get("acquisitionId"),
    "schemaVersion": 10,
    "configuration": metadata.get("configuration"),
    "session": {"durationMs": duration_ms, "durationSource": duration_source,
                "stopReason": metadata.get("stopReason"),
                "recoveryState": metadata.get("recoveryState")},
    "outcomes": {key: int(outcomes[key]) for key in ("SUCCESS","ERROR","TIMEOUT","CANCELLED")},
    "successFps": len(success_df)/duration_s,
    "attemptRatePerSecond": len(frame_df)/duration_s,
    "callbackAccounting": {name: export_summary.get(name) for name in ("analyzerCallbacks",*counter_names,"cameraXInternalDrops")},
    "latencySuccessfulMs": latency_all,
    "latencyPostFirstSuccessMs": latency_steady,
    "firstSuccessSeparated": FIRST_SUCCESS_TO_SEPARATE,
    "latencyTargetPassFractionAmongSuccesses": deadline_rates,
    "failureMix": failure_mix.to_dict("records"),
    "networkMix": network_mix.to_dict("records"),
    "qualityCoverage": quality_coverage,
    "energy": energy,
    "auditStatus": "PASS" if not findings else ("FAIL" if "ERROR" in set(item["severity"] for item in findings) else "WARN"),
    "auditFindings": findings,
    "interpretation": [
        "E2E is admission-to-result-publication, not sensor-exposure-to-physical-display.",
        "Failure attempts are excluded from successful-latency quantiles, not from outcome rates.",
        "Phone HTTP round-trip minus server duration includes transport, protocol, and scheduling, not VPN-only latency.",
        "sourceAgeMs is result-publication age; sourceAdmissionAgeMs is a conservative scene-age proxy.",
        "Battery discharge energy is whole-device and not idle-subtracted; plugged runs have no discharge estimate.",
        "No detected PPE is not proof of absent PPE. These are within-run, temporally correlated observations."
    ],
}
def json_safe(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (Path,)): return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")
(output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=json_safe), encoding="utf-8")
print("Audit:", report["auditStatus"], "| findings:", len(findings))
print("Output directory:", output_dir)
print("Input ZIP remains untouched:", zip_path)
analysis_bundle = output_root / f"{run_key}_analysis.zip"
with zipfile.ZipFile(analysis_bundle, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for artifact in sorted(output_dir.iterdir()):
        if artifact.is_file():
            bundle.write(artifact, arcname=artifact.name)
print("Derived analysis bundle:", analysis_bundle)
if DOWNLOAD_ANALYSIS_ZIP and not os.environ.get("PPE_ZIP_PATH"):
    from google.colab import files
    files.download(str(analysis_bundle))
