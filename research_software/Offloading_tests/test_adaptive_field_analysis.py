"""Synthetic schema-12 fixture; never reads field/test acquisitions."""

import csv
import io
import json
import os
import runpy
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from PIL import Image

from adaptive_field_analysis import (load_run, frame_table, decision_table, run_metrics,
                                     score_annotations)


def fixture(path: Path):
    metadata = {"acquisitionId": "EXP_SYNTHETIC", "schemaVersion": 12,
                "recoveryState": "COMPLETE", "sessionStartElapsedNs": 1_000_000_000,
                "sessionDurationElapsedMs": 3100,
                "configuration": {"offloadingStrategy": "REINFORCEMENT_LEARNING",
                                  "configuredLocalModelSha256": "local-hash", "remoteModelSha256": "remote-hash",
                                  "selectedPPEs": ["HELMET", "SAFETY_VEST", "GLOVES"],
                                  "fps": 30, "videoQuality": "720p", "compressionLevel": 80,
                                  "lucasKanadeEnabled": True}}
    summary = {"schemaVersion": 12, "attemptedFrames": 2}
    frame = {"schemaVersion": 12, "frameId": "one", "outcome": "SUCCESS",
             "processingSegment": "LOCAL", "attemptDurationMs": 40,
             "timingTrace": {"milestonesElapsedNs": {"ADMITTED": 1_000_000_000},
                             "stageDurationsMs": {"admissionToPublication": 39}},
             "decisionContext": {"sourceAdmissionAgeMs": 0},
             "metricsSnapshot": {"networkStatus": {"networkType": "WIFI"}},
             "imageReference": "images/decision_000001.jpg"}
    remote_frame = {**frame, "frameId": "two", "processingSegment": "REMOTE",
                    "imageReference": "images/decision_000002.jpg",
                    "timingTrace": {"milestonesElapsedNs": {"ADMITTED": 2_000_000_000},
                                    "stageDurationsMs": {"admissionToPublication": 150}},
                    "remoteInference": {"roundTripMs": 145, "encodedBytes": 1000,
                                        "responseBytes": 200}}
    box = {"className": "person", "confidence": .9,
           "boxNormalized": {"x": .1, "y": .1, "width": .4, "height": .5}}
    decisions = [
        {"schemaVersion": 12, "sampleIndex": 1, "decisionElapsedNs": 1_000_000_000,
         "route": "LOCAL", "kind": "FORCED_FIRST_LOCAL", "pRemote": None,
         "observation21": [0]*21, "imageReference": "images/decision_000001.jpg",
         "imageCaptureMs": 12, "visibleDetections": None, "visibleLkApplied": False},
        {"schemaVersion": 12, "sampleIndex": 2, "decisionElapsedNs": 2_000_000_000,
         "route": "REMOTE", "kind": "ADAPTIVE_POLICY", "pRemote": .8,
         "observation21": [0]*21, "imageReference": "images/decision_000002.jpg",
         "imageCaptureMs": 13, "visibleDetections": [box], "visibleLkApplied": False,
         "visibleSourceAdmissionAgeMs": 1000},
        {"schemaVersion": 12, "sampleIndex": 3, "decisionElapsedNs": 3_000_000_000,
         "route": "REMOTE", "kind": "ADAPTIVE_POLICY", "pRemote": .9,
         "observation21": [0]*21, "imageReference": "images/decision_000003.jpg",
         "imageCaptureMs": 12, "visibleDetections": [box], "visibleLkApplied": True,
         "visibleSourceAdmissionAgeMs": 1000},
    ]
    jpg = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(jpg, format="JPEG")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.json", json.dumps(metadata))
        archive.writestr("summary.json", json.dumps(summary))
        archive.writestr("frames.jsonl", "\n".join(map(json.dumps, [frame, remote_frame])) + "\n")
        archive.writestr("battery_samples.jsonl", "")
        archive.writestr("routing_decisions.jsonl", "\n".join(map(json.dumps, decisions)) + "\n")
        for index in range(1, 4):
            archive.writestr(f"images/decision_{index:06}.jpg", jpg.getvalue())


class FieldAnalysisTest(unittest.TestCase):
    def test_metrics_and_ground_truth_missingness(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.zip"
            fixture(path)
            run = load_run({"path": path, "scenario": "S1", "link": "wifi_lan", "replicate": "01"})
            frames, decisions = frame_table(run), decision_table(run)
            metrics = run_metrics(run, frames, decisions)
            self.assertEqual(metrics["switches"], 1)
            self.assertAlmostEqual(metrics["remote_route_fraction"], 2/3)
            self.assertEqual(metrics["decision_images"], 3)
            self.assertTrue(frames.publication_ms.notna().all())
            annotation = Path(tmp) / "annotations.csv"
            with annotation.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["acquisitionId", "sampleIndex", "imageReference",
                    "annotated", "class_name", "x1", "y1", "x2", "y2"])
                writer.writeheader()
                writer.writerow({"acquisitionId": "EXP_SYNTHETIC", "sampleIndex": 2,
                    "imageReference": "images/decision_000002.jpg", "annotated": "true",
                    "class_name": "person", "x1": .1, "y1": .1, "x2": .5, "y2": .6})
            scored = score_annotations(run, annotation)
            self.assertEqual(len(scored), 1)
            self.assertEqual(scored.iloc[0].macro_f1, 1.0)

    def test_notebook_source_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.zip"
            fixture(path)
            here = Path(__file__).resolve().parent
            with patch.dict(os.environ, {"PPE_ANALYSIS_ZIPS_JSON": json.dumps([str(path)])}):
                previous = Path.cwd()
                try:
                    os.chdir(here)
                    runpy.run_path(str(here / "adaptive_field_analysis_source.py"), run_name="__main__")
                finally:
                    os.chdir(previous)
            result_dir = Path(tmp) / "synthetic_analysis"
            self.assertTrue((result_dir / "run_metrics.csv").is_file())
            self.assertTrue((result_dir / "analysis_manifest.json").is_file())
            self.assertTrue((result_dir / "annotation_template.csv").is_file())
            self.assertFalse((result_dir / "annotated_quality_summary.csv").exists())

    def test_legacy_static_export_has_operational_metrics_but_no_policy_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            current = Path(tmp) / "current.zip"
            legacy = Path(tmp) / "legacy.zip"
            fixture(current)
            with zipfile.ZipFile(current) as source, zipfile.ZipFile(legacy, "w") as target:
                for name in ("metadata.json", "summary.json", "frames.jsonl", "battery_samples.jsonl"):
                    data = source.read(name).decode()
                    if name.endswith(".json"):
                        obj = json.loads(data)
                        obj["schemaVersion"] = 10
                        if name == "metadata.json":
                            obj["configuration"]["offloadingStrategy"] = "ALWAYS_LOCAL"
                        data = json.dumps(obj)
                    else:
                        rows = [json.loads(row) for row in data.splitlines()]
                        for row in rows:
                            row["schemaVersion"] = 10
                            if name == "frames.jsonl":
                                row["processingSegment"] = "LOCAL"
                        data = "\n".join(map(json.dumps, rows))
                    target.writestr(name, data)
            run = load_run({"path": legacy, "scenario": "S1", "link": "wifi_lan", "replicate": "01"})
            self.assertEqual(len(run.decisions), 0)
            metrics = run_metrics(run, frame_table(run), decision_table(run))
            self.assertEqual(metrics["remote_route_fraction"], 0.0)
            self.assertEqual(metrics["decision_images"], 0)


if __name__ == "__main__":
    unittest.main()
