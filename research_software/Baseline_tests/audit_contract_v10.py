"""Read-only schema-10 pilot audit for exported acquisition ZIPs.

Usage: python audit_contract_v10.py experiment1.zip experiment2.zip ...
This is a pilot diagnostic, not the final baseline analysis notebook.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path


PPE_CLASSES = ("helmet", "safety_vest", "gloves", "safety_boots")


def quantiles(values):
    ordered = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not ordered:
        return None

    def pick(q):
        index = (len(ordered) - 1) * q
        lower, upper = math.floor(index), math.ceil(index)
        return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower), 3)

    return {"n": len(ordered), "mean": round(statistics.mean(ordered), 3),
            "p05": pick(.05), "p50": pick(.5), "p95": pick(.95),
            "p99": pick(.99), "max": round(ordered[-1], 3)}


def rows(archive, name):
    with archive.open(name) as stream:
        for line_number, raw in enumerate(stream, 1):
            try:
                yield json.loads(raw)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError(f"{name}:{line_number}: invalid JSON") from error


def audit(path):
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        summary = json.loads(archive.read("summary.json"))
        frames = list(rows(archive, "frames.jsonl"))
        battery = list(rows(archive, "battery_samples.jsonl"))

    problems = Counter()
    outcomes = Counter(frame.get("outcome") for frame in frames)
    if len(frames) != summary.get("attemptedFrames"):
        problems["summary_attempt_count_mismatch"] += 1
    for outcome, expected in summary.get("outcomes", {}).items():
        if outcomes[outcome] != expected:
            problems["summary_outcome_count_mismatch"] += 1
    frame_ids = set()
    published = {}
    contexts = Counter()
    raw_counts = Counter()
    classes = Counter()
    person_counts = []
    track_status = Counter()
    source_ages = []
    source_admission_ages = []
    source_lag_frames = []
    quality_coverage = Counter()
    stages = {}
    extra = {"inferenceTime": [], "attemptDurationMs": [], "cpuUsage": [],
             "batteryTemperature": [], "thermalHeadroom": [], "batteryCurrentMicroAmps": []}
    placement = Counter()
    callback_times = []
    nonzero_ppe_frames = 0
    first_success_context = None

    for position, frame in enumerate(frames):
        if frame.get("schemaVersion") != 10:
            problems["wrong_frame_schema"] += 1
        frame_id = frame.get("frameId")
        if not frame_id or frame_id in frame_ids:
            problems["duplicate_or_missing_frame_id"] += 1
        frame_ids.add(frame_id)
        context = frame.get("decisionContext")
        if not isinstance(context, dict):
            problems["missing_decision_context"] += 1
            context = {}
        feature_version = context.get("stateFeatureVersion")
        if feature_version not in (1, 2) or context.get("freshnessLimitMs") != 1000:
            problems["unexpected_feature_version_or_freshness"] += 1
        available = context.get("observationAvailable")
        reason = context.get("observationMissingReason")
        contexts["available" if available else reason or "missing_without_reason"] += 1
        source_id = context.get("sourceFrameId")
        decision_ns = context.get("decisionElapsedNs")
        source_ns = context.get("sourceResultPublishedElapsedNs")
        age = context.get("sourceAgeMs")
        source_admitted_ns = context.get("sourceAdmittedElapsedNs")
        admission_age = context.get("sourceAdmissionAgeMs")
        if available:
            if source_id not in published or source_ns is None or decision_ns is None:
                problems["available_without_prior_success"] += 1
            else:
                source_position, recorded_ns, source_people, recorded_admitted_ns = published[source_id]
                source_lag_frames.append(position - source_position)
                if source_ns > recorded_ns or source_ns > decision_ns:
                    problems["causal_publication_violation"] += 1
                if context.get("sourcePersons") != source_people:
                    problems["source_person_snapshot_mismatch"] += 1
                if feature_version == 2 and source_admitted_ns != recorded_admitted_ns:
                    problems["source_admission_mismatch"] += 1
            if reason is not None or age is None or not (0 <= age <= 1000):
                problems["invalid_available_missingness_or_age"] += 1
            if context.get("sourcePersons") is None or context.get("sourcePersonCount") != len(context["sourcePersons"]):
                problems["invalid_source_persons"] += 1
            if age is not None:
                source_ages.append(age)
            if feature_version == 2 and (source_admitted_ns is None or admission_age is None):
                problems["missing_source_admission_age"] += 1
        elif context.get("sourcePersons") is not None or context.get("sourcePersonCount") is not None:
            problems["unavailable_context_contains_persons"] += 1
        if source_ns is not None and decision_ns is not None and age is not None:
            if abs((decision_ns - source_ns) / 1e6 - age) > 0.01:
                problems["source_age_arithmetic"] += 1
        if feature_version == 2:
            if source_id is None and (source_admitted_ns is not None or admission_age is not None):
                problems["admission_age_without_source"] += 1
            if source_admitted_ns is not None and decision_ns is not None and admission_age is not None:
                if source_ns is None or not (0 <= source_admitted_ns <= source_ns <= decision_ns):
                    problems["source_admission_order"] += 1
                if abs((decision_ns - source_admitted_ns) / 1e6 - admission_age) > 0.01:
                    problems["source_admission_age_arithmetic"] += 1
                if age is not None and admission_age < age:
                    problems["admission_age_less_than_publication_age"] += 1
                source_admission_ages.append(admission_age)
        if first_success_context is None and frame.get("outcome") == "SUCCESS":
            first_success_context = reason

        trace = frame.get("timingTrace") or {}
        marks = trace.get("milestonesElapsedNs") or {}
        duration = trace.get("stageDurationsMs") or {}
        if frame.get("outcome") == "SUCCESS":
            pub_ns = marks.get("RESULT_PUBLISHED")
            if pub_ns is None:
                problems["success_without_publication_timestamp"] += 1
            else:
                # The policy-state commit precedes the UI timestamp by a small interval.
                published[frame_id] = (position, pub_ns,
                                       (frame.get("detectionResult") or {}).get("personQuality"),
                                       marks.get("ADMITTED"))
            if marks.get("ADMITTED") is not None:
                callback_times.append(marks["ADMITTED"])
            detection = frame.get("detectionResult")
            if not isinstance(detection, dict):
                problems["success_without_detection_result"] += 1
                continue
            raw = detection.get("postNmsDetections")
            complete = detection.get("postNmsComplete")
            raw_counts["complete" if complete else "incomplete"] += 1
            if raw is None:
                problems["success_without_raw_list"] += 1
                raw = []
            elif not isinstance(raw, list):
                problems["invalid_raw_list"] += 1
                raw = []
            ids = [item.get("detectionId") for item in raw]
            if len(ids) != len(set(ids)):
                problems["duplicate_raw_detection_id"] += 1
            model_geometry = detection.get("modelInputGeometry")
            if model_geometry is None:
                problems["missing_model_geometry"] += 1
            person_raw = [item for item in raw if item.get("className") == "person"]
            people = detection.get("personQuality")
            if complete and (people is None or len(people) != len(person_raw) or
                             detection.get("personCount") != len(person_raw)):
                problems["person_count_or_quality_mismatch"] += 1
            for item in raw:
                classes[item.get("className")] += 1
                box = item.get("boxNormalized") or {}
                values = [box.get(key) for key in ("x", "y", "width", "height")]
                if any(value is None or not math.isfinite(value) for value in values):
                    problems["invalid_raw_box"] += 1
                elif values[2] <= 0 or values[3] <= 0 or values[0] < -0.002 or values[1] < -0.002 or values[0] + values[2] > 1.002 or values[1] + values[3] > 1.002:
                    problems["raw_box_out_of_bounds"] += 1
                elif model_geometry:
                    model_box = item.get("boxModelPixels") or {}
                    fw, fh = detection.get("frameWidth"), detection.get("frameHeight")
                    expected = {
                        "x": model_geometry["paddingX"] + values[0] * fw * model_geometry["scaleX"],
                        "y": model_geometry["paddingY"] + values[1] * fh * model_geometry["scaleY"],
                        "width": values[2] * fw * model_geometry["scaleX"],
                        "height": values[3] * fh * model_geometry["scaleY"],
                    }
                    if any(model_box.get(key) is None or abs(model_box[key] - value) > 0.02
                           for key, value in expected.items()):
                        problems["model_box_transform_mismatch"] += 1
            if any(item.get("className") in PPE_CLASSES for item in raw):
                nonzero_ppe_frames += 1
            if people is not None:
                person_counts.append(len(people))
                for person in people:
                    track_status[person.get("trackStatus")] += 1
                    box = next((item["boxNormalized"] for item in person_raw
                                if item.get("detectionId") == person.get("personId")), None)
                    if box is None:
                        problems["quality_person_without_raw_person"] += 1
                    elif person.get("personAreaFraction") is not None and abs(person["personAreaFraction"] - box["width"] * box["height"]) > 1e-4:
                        problems["person_area_mismatch"] += 1
                    if box and person.get("personAspectRatioPixels") is not None:
                        expected_ratio = (box["width"] * detection["frameWidth"]) / (box["height"] * detection["frameHeight"])
                        if abs(person["personAspectRatioPixels"] - expected_ratio) > 1e-4:
                            problems["person_aspect_mismatch"] += 1
                    by_class = person.get("ppeByClass") or {}
                    if set(by_class) != set(PPE_CLASSES):
                        problems["missing_ppe_class_quality"] += 1
                    temporal = person.get("temporalByClass") or {}
                    if set(temporal) != set(PPE_CLASSES):
                        problems["missing_temporal_class_quality"] += 1
                    for kind in PPE_CLASSES:
                        value = temporal.get(kind) or {}
                        quality_coverage[f"{kind}_variance_present"] += value.get("confidenceVariance") is not None
                        quality_coverage[f"{kind}_detection_present"] += (by_class.get(kind) or {}).get("detectedCount", 0) > 0
            local = detection.get("localExecution") or {}
            placement[(local.get("requested"), local.get("configuredBackend"),
                       local.get("acceleratorPlacementVerified"), local.get("fallbackReason"))] += 1
        elif frame.get("detectionResult") is not None:
            problems["failed_attempt_has_detection"] += 1
        if context.get("sourceFrameId") is not None and context["sourceFrameId"] in published:
            source_position, _, _, _ = published[context["sourceFrameId"]]
            if source_position >= position:
                problems["source_not_earlier_frame"] += 1
        for name, value in duration.items():
            if value is not None:
                if value < 0:
                    problems["negative_stage_duration"] += 1
                stages.setdefault(name, []).append(value)
        for name in ("inferenceTime", "attemptDurationMs"):
            extra[name].append(frame.get(name))
        snapshot = frame.get("metricsSnapshot") or {}
        for name in ("cpuUsage", "batteryTemperature", "thermalHeadroom"):
            extra[name].append(snapshot.get(name))
        extra["batteryCurrentMicroAmps"].append(snapshot.get("batteryCurrentNowMicroAmps"))

    battery_first = battery[0] if battery else {}
    battery_last = battery[-1] if battery else {}
    battery_series = {name: quantiles(item.get(name) for item in battery)
                      for name in ("batteryCurrentNowMicroAmps", "batteryVoltageMilliVolts",
                                   "batteryTemperature", "batteryChargeCounterMicroAmpHours")}
    return {
        "file": Path(path).name,
        "configuration": {key: metadata.get("configuration", {}).get(key) for key in
                          ("configuredLocalModel", "localModelSha256", "localQuantization",
                           "localAcceleration", "fps", "videoQuality", "selectedPPEs")},
        "schema": [metadata.get("schemaVersion"), summary.get("schemaVersion")],
        "counts": {"frames": len(frames), "outcomes": outcomes,
                   "callbacks": summary.get("analyzerCallbacks"),
                   "rateLimited": summary.get("rateLimitedCallbacks"),
                   "raw": raw_counts, "classes": classes,
                   "framesWithAnyPpe": nonzero_ppe_frames},
        "durationS": round((callback_times[-1] - callback_times[0]) / 1e9, 2) if len(callback_times) > 1 else None,
        "contexts": contexts, "firstSuccessMissingReason": first_success_context,
        "sourceAgeMs": quantiles(source_ages),
        "sourceAdmissionAgeMs": quantiles(source_admission_ages),
        "sourceLagFrames": quantiles(source_lag_frames),
        "personCount": quantiles(person_counts), "trackStatus": track_status,
        "qualityCoverage": quality_coverage, "placement": {str(k): v for k, v in placement.items()},
        "timing": {name: quantiles(values) for name, values in stages.items()},
        "other": {name: quantiles(values) for name, values in extra.items()},
        "battery": {"samples": len(battery), "first": battery_first, "last": battery_last,
                    "series": battery_series},
        "problems": problems,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for name in sys.argv[1:]:
        print(json.dumps(audit(name), indent=2, ensure_ascii=False))
