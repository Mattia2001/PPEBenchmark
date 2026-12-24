"""Read-only whole-device battery/thermal comparison for the schema-10 ZIPs.

Current and voltage are BatteryManager observations, not external power-meter
measurements. All integrations are descriptive and include display/camera/OS.
"""

from __future__ import annotations

import json
import statistics
import sys
import zipfile
from pathlib import Path


def load_lines(archive, name):
    with archive.open(name) as stream:
        return [json.loads(line) for line in stream]


def summarize(path):
    with zipfile.ZipFile(path) as archive:
        battery = load_lines(archive, "battery_samples.jsonl")
        frames = load_lines(archive, "frames.jsonl")
    successful = [frame for frame in frames if frame["outcome"] == "SUCCESS"]
    duration_h = (battery[-1]["sampleTimestampMs"] - battery[0]["sampleTimestampMs"]) / 3_600_000
    delta_mah = (battery[0]["batteryChargeCounterMicroAmpHours"] -
                 battery[-1]["batteryChargeCounterMicroAmpHours"]) / 1000
    integrated_mah = 0.0
    integrated_wh = 0.0
    for first, second in zip(battery, battery[1:]):
        dt_h = (second["sampleTimestampMs"] - first["sampleTimestampMs"]) / 3_600_000
        assert 0 < dt_h < 5 / 3600, "Unexpected battery-sample gap"
        current_a = -((first["batteryCurrentNowMicroAmps"] +
                       second["batteryCurrentNowMicroAmps"]) / 2) / 1e6
        voltage_v = ((first["batteryVoltageMilliVolts"] +
                      second["batteryVoltageMilliVolts"]) / 2) / 1000
        integrated_mah += current_a * dt_h * 1000
        integrated_wh += current_a * voltage_v * dt_h
    temp = [sample["batteryTemperature"] for sample in battery]
    changes = [(sample["sampleTimestampMs"] - battery[0]["sampleTimestampMs"]) / 1000
               for prior, sample in zip(battery, battery[1:])
               if sample["batteryTemperature"] != prior["batteryTemperature"]]
    thermal = [(frame["metricsSnapshot"] or {}).get("thermalHeadroom") for frame in successful]
    thermal = [value for value in thermal if value is not None]
    current = [sample["batteryCurrentNowMicroAmps"] for sample in battery]
    return {
        "file": Path(path).name,
        "successes": len(successful),
        "sample_count": len(battery),
        "sample_duration_s": round(duration_h * 3600, 1),
        "plugged_values": sorted({sample["batteryPlugged"] for sample in battery}),
        "charge_counter_delta_mAh": round(delta_mah, 3),
        "current_integral_mAh": round(integrated_mah, 3),
        "integrated_energy_Wh_approx": round(integrated_wh, 4),
        "mean_power_W_approx": round(integrated_wh / duration_h, 3),
        "charge_counter_uAh_per_success": round(delta_mah * 1000 / len(successful), 2),
        "energy_mWh_per_success_approx": round(integrated_wh * 1000 / len(successful), 3),
        "current_mA_median": round(statistics.median(current) / 1000, 1),
        "battery_temp_first_last_C": [temp[0], temp[-1]],
        "battery_temp_unique_C": sorted(set(temp)),
        "battery_temp_change_seconds": [round(value, 1) for value in changes],
        "thermal_headroom_first_last": [round(thermal[0], 3), round(thermal[-1], 3)] if thermal else None,
        "thermal_headroom_median": round(statistics.median(thermal), 3) if thermal else None,
    }


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(json.dumps(summarize(name), ensure_ascii=False))
