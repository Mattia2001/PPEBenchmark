"""Non-destructive pre-departure audit; no inference or quality scoring."""
import collections
import hashlib
import json
import zipfile
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--network', choices=['01_wifi_lan', '02_5g_smartvpn'])
parser.add_argument('--replicate')
parser.add_argument('--report-name', default='pre_departure_audit_2026-12-01.json')
args = parser.parse_args()
report = []
for folder in ([args.network] if args.network else ('01_wifi_lan', '02_5g_smartvpn')):
    for path in sorted((ROOT / folder).rglob('*.zip')):
        if args.replicate and args.replicate not in path.parts:
            continue
        row = {'path': str(path.relative_to(ROOT)), 'issues': []}
        try:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                if bad: row['issues'].append('CRC failure: ' + bad)
                m = json.loads(z.read('metadata.json'))
                s = json.loads(z.read('summary.json'))
                f = [json.loads(x) for x in z.read('frames.jsonl').splitlines() if x.strip()]
                d = [json.loads(x) for x in z.read('routing_decisions.jsonl').splitlines() if x.strip()]
                battery = [json.loads(x) for x in z.read('battery_samples.jsonl').splitlines() if x.strip()]
                c = m['configuration']
                row.update(id=m['acquisitionId'], schema=m['schemaVersion'], recovery=m.get('recoveryState'),
                    duration_s=m.get('sessionDurationElapsedMs', 0)/1000, configuration=c,
                    frames=len(f), decisions=len(d), battery_samples=len(battery),
                    outcomes=dict(collections.Counter(x.get('outcome') for x in f)),
                    segments=dict(collections.Counter(x.get('processingSegment') for x in f)),
                    networks=dict(collections.Counter(str((x.get('metricsSnapshot') or {}).get('networkStatus',{}).get('networkType')) for x in f)),
                    vpn=dict(collections.Counter(str(((x.get('metricsSnapshot') or {}).get('networkStatus') or {}).get('vpnActive')) for x in f)))
                refs = [x.get('imageReference') for x in d]
                row['images'] = sum(bool(x) and x in z.namelist() for x in refs)
                row['visible_samples'] = sum(x.get('visibleDetections') is not None for x in d)
                row['routes'] = dict(collections.Counter(x['route'] for x in d))
                row['switches'] = sum(a['route'] != b['route'] for a,b in zip(d,d[1:]))
                row['backends'] = dict(collections.Counter(str(((x.get('detectionResult') or {}).get('localExecution') or {}).get('configuredBackend')) for x in f if x.get('processingSegment')=='LOCAL'))
                row['max_decision_gap_s'] = max(((b['decisionElapsedNs']-a['decisionElapsedNs'])/1e9 for a,b in zip(d,d[1:])),default=0)
                checks = {'fps':30,'videoQuality':'720p','compressionLevel':80,'configuredLocalModel':'YOLO26N_V2','configuredLocalAcceleration':'NPU','configuredLocalQuantization':'FP32'}
                for key,val in checks.items():
                    if c.get(key)!=val: row['issues'].append(f'{key}: {c.get(key)} != {val}')
                if set(c.get('selectedPPEs',[])) != {'HELMET','SAFETY_VEST','GLOVES'}: row['issues'].append('PPE class mismatch')
                if c.get('adaptiveExploratory'): row['issues'].append('Exploratory configuration')
                expected = 'REINFORCEMENT_LEARNING' if 'adaptive_lk' in path.parts else 'ALWAYS_LOCAL' if 'always_local_npu' in path.parts else 'ALWAYS_OFFLOAD'
                if c['offloadingStrategy']!=expected: row['issues'].append('Folder/strategy mismatch')
                if expected!='ALWAYS_OFFLOAD' and c.get('configuredLocalModelSha256')!='a6dbc77ae77382c9cf2d96c4269a063fd5e4537f5f97f2d2d9db85867fa2a571': row['issues'].append('Local hash mismatch')
                if expected=='REINFORCEMENT_LEARNING' and c.get('adaptiveCheckpointSha256')!='802216ee8a4973720cd880e79a33eeb13627cac2db3a12909c65a1412495b130': row['issues'].append('Policy hash mismatch')
                def area(x):
                    return max((b['boxNormalized']['width']*b['boxNormalized']['height'] for b in (x.get('visibleDetections') or []) if b.get('className')=='person'),default=None)
                areas = [area(x) for x in d]
                import statistics
                row['person_area_thirds'] = [statistics.median(v) if (v := [a for a in areas[i*len(areas)//3:(i+1)*len(areas)//3] if a is not None]) else None for i in range(3)]
                if expected!='ALWAYS_LOCAL':
                    if c.get('remoteModelId')!='yolo26n-ppe-v2-960': row['issues'].append('Remote model mismatch')
                    if c.get('remoteModelSha256')!='1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540': row['issues'].append('Remote hash mismatch')
                    if c.get('lucasKanadeEnabled') != ('always_remote_senza_lk' not in path.parts): row['issues'].append('LK setting mismatch')
                    remote_metrics = [x['remoteInference'] for x in f if x.get('processingSegment')=='REMOTE' and x.get('outcome')=='SUCCESS' and x.get('remoteInference')]
                    row['remote_response_models'] = dict(collections.Counter(x.get('modelId') for x in remote_metrics))
                    row['remote_response_sizes'] = dict(collections.Counter(str(x.get('inputSize')) for x in remote_metrics))
                    row['remote_response_hashes'] = dict(collections.Counter(x.get('modelSha256') for x in remote_metrics))
                    if not remote_metrics: row['issues'].append('No successful remote identity evidence')
                    if any(x.get('modelId')!='yolo26n-ppe-v2-960' or x.get('inputSize')!=960 or x.get('modelSha256')!='1d2aa9e26452c7413c279a018f050ef291f42b8d67dd60defc48161dc9a8b540' for x in remote_metrics): row['issues'].append('ACTUAL REMOTE RESPONSE MODEL MISMATCH')
                if m.get('recoveryState')!='COMPLETE': row['issues'].append('Incomplete export')
                if len(f)!=s.get('attemptedFrames'): row['issues'].append('Attempt count mismatch')
                if row['images']!=len(d): row['issues'].append('Missing decision JPEGs')
                if len(d)<row['duration_s']*.75: row['issues'].append('Low decision sample rate')
                if len({x['frameId'] for x in f})!=len(f): row['issues'].append('Duplicate frame IDs')
                row['image_crc_checked'] = True
        except Exception as e:
            row['issues'].append(repr(e))
        report.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='configuration'},ensure_ascii=False),flush=True)
dest=ROOT/'90_protocollo_e_ground_truth'/args.report_name
dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print('REPORT',dest)
