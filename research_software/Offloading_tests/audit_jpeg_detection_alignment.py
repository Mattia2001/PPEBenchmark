"""Read-only timestamp audit of sampled JPEGs versus visible detection sources."""
import csv
import json
from pathlib import Path
import statistics as st
import zipfile

REP = Path(__file__).parent / '01_wifi_lan/S1_scena_A_allPPE_andata_ritorno/adaptive_lk/rep_01'
SOURCE = REP / 'S1_WiFi_scenaA_allPPE_adaptive_LK.zip'
GT = REP / 'S1_WiFi_scenaA_allPPE_adaptive_LK_analysis/annotation_template.csv'
with GT.open(newline='',encoding='utf-8') as f:
    samples=sorted({int(r['sampleIndex']) for r in csv.DictReader(f) if r['annotated']=='True'})
with zipfile.ZipFile(SOURCE) as z:
    decisions={r['sampleIndex']:r for r in (json.loads(x) for x in z.read('routing_decisions.jsonl').splitlines())}
    frames={r['frameId']:r for r in (json.loads(x) for x in z.read('frames.jsonl').splitlines())}
rows=[]
for idx in samples:
    d=decisions[idx]
    f=frames.get(d['visibleSourceFrameId'])
    source_sensor=f['timingTrace'].get('sensorTimestampNs') if f else None
    current_sensor=d.get('cameraSensorTimestampNs')
    rows.append({'index':idx,'segment':d.get('visibleSourceSegment'),
        'jpeg_sensor_minus_source_sensor_ms':(current_sensor-source_sensor)/1e6 if current_sensor and source_sensor else None,
        'decision_minus_source_admission_ms':d.get('visibleSourceAdmissionAgeMs'),
        'decision_minus_jpeg_sensor_ms':(d['decisionElapsedNs']-current_sensor)/1e6 if current_sensor else None,
        'jpeg_encode_ms':d.get('imageCaptureMs'),
        'visible_boxes':len(d['visibleDetections']) if d.get('visibleDetections') is not None else None,
        'lk':d.get('visibleLkApplied')})
print('samples',len(rows))
for k in ('jpeg_sensor_minus_source_sensor_ms','decision_minus_source_admission_ms',
          'decision_minus_jpeg_sensor_ms','jpeg_encode_ms'):
    vals=[r[k] for r in rows if r[k] is not None]
    print(k,'n',len(vals),'min',round(min(vals),1),'median',round(st.median(vals),1),'p95',round(sorted(vals)[int(.95*(len(vals)-1))],1),'max',round(max(vals),1))
print('missing visible',sum(r['visible_boxes'] is None for r in rows),'LK applied',sum(bool(r['lk']) for r in rows))
for r in rows:
    print(r)
