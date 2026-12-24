"""Read-only field annotation/display alignment audit, never writes F1 outputs."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import statistics as st
import zipfile

ROOT=Path(__file__).parent
def io_path(p):
    return Path('\\\\?\\'+str(p.resolve())) if os.name=='nt' else p

def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0

rows=[]
for net in ('01_wifi_lan','02_5g_smartvpn'):
    for rep in sorted((ROOT/net).rglob('rep_*')):
        if not rep.is_dir() or rep.name not in ('rep_01','rep_02','rep_03'): continue
        manifest=rep/'sampling_cvat_20_v1/manifest.json'
        if manifest.exists():
            source=rep/Path(json.loads(manifest.read_text(encoding='utf-8'))['path']).name
        else:
            with (rep/'sampling_pilot_20_v1/manifest.csv').open(encoding='utf-8-sig',newline='') as f:
                source=rep/next(csv.DictReader(f))['source_zip']
        gt=rep/(source.stem+'_analysis')/'annotation_template.csv'
        with io_path(gt).open(encoding='utf-8',newline='') as f:
            annotations=list(csv.DictReader(f))
        gt_by_idx=defaultdict(list)
        for a in annotations:gt_by_idx[int(a['sampleIndex'])].append(a)
        with zipfile.ZipFile(io_path(source)) as z:
            decisions={d['sampleIndex']:d for d in (json.loads(x) for x in z.read('routing_decisions.jsonl').splitlines())}
            frames={f['frameId']:f for f in (json.loads(x) for x in z.read('frames.jsonl').splitlines())}
        for idx,gt_rows in gt_by_idx.items():
            d=decisions[idx];frame=frames.get(d.get('visibleSourceFrameId'))
            src_sensor=frame['timingTrace'].get('sensorTimestampNs') if frame else None
            cur_sensor=d.get('cameraSensorTimestampNs')
            pred=d.get('visibleDetections')
            gt_person=[tuple(float(a[k]) for k in ('x1','y1','x2','y2')) for a in gt_rows if a['class_name']=='person']
            pred_person=[]
            for p in pred or []:
                if p.get('className')=='person':
                    b=p['boxNormalized'];pred_person.append((b['x'],b['y'],b['x']+b['width'],b['y']+b['height']))
            best=max((iou(a,b) for a in gt_person for b in pred_person),default=None)
            rows.append({'net':net,'strategy':rep.parent.name,'rep':str(rep.relative_to(ROOT)),
                         'idx':idx,'source':d.get('visibleSourceSegment'),'route':d.get('route'),
                         'sensor_gap_ms':(cur_sensor-src_sensor)/1e6 if cur_sensor and src_sensor else None,
                         'admission_age_ms':d.get('visibleSourceAdmissionAgeMs'),
                         'visible':pred is not None,'lk':bool(d.get('visibleLkApplied')),
                         'person_gt':bool(gt_person),'person_pred':bool(pred_person),'best_person_iou':best})
print('runs',len({r['rep'] for r in rows}),'annotated images',len(rows))
print('requested_route_differs_from_visible_source',sum(r['route']!=r['source'] for r in rows))
for key,group in sorted(defaultdict(list,((k,[r for r in rows if (r['net'],r['source'])==k]) for k in {(r['net'],r['source']) for r in rows})).items()):
    ages=[r['sensor_gap_ms'] for r in group if r['sensor_gap_ms'] is not None]
    person=[r for r in group if r['person_gt']]
    print(key,'n',len(group),'visible',sum(r['visible'] for r in group),'LK',sum(r['lk'] for r in group),
          'sensor_gap_median_max_ms',round(st.median(ages),1) if ages else None,round(max(ages),1) if ages else None,
          'person_IoU>=.5',sum(r['best_person_iou'] is not None and r['best_person_iou']>=.5 for r in person),'/',len(person))
print('missing visible samples')
for r in rows:
    if not r['visible']:print(r['rep'],r['idx'])
print('remote unpropagated samples')
for r in rows:
    if r['source']=='REMOTE' and not r['lk'] and r['visible']:print(r['rep'],r['idx'],round(r['sensor_gap_ms'],1) if r['sensor_gap_ms'] is not None else None)
