"""Audit and aggregate the 48 completed field-study analyses.

Read-only on original ZIPs, CVAT exports and per-run analysis directories.
Writes only under 91_analisi_confronti/global_2026-12-10.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import statistics as st

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'91_analisi_confronti/global_2026-12-10'
REQUIRED=('analysis_manifest.json','run_metrics.csv','annotation_template.csv',
          'annotated_visible_quality.csv','annotated_quality_summary.csv',
          'annotated_quality_by_class.csv','attempts.csv','routing_decisions.csv')
CLASSES=('person','helmet','safety_vest','gloves')

def io_path(p):
    return Path('\\\\?\\'+str(p.resolve())) if os.name=='nt' else p
def read_csv(p):
    with io_path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read_json(p):
    return json.loads(io_path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with io_path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def f(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError,ValueError):return math.nan
def mean(v):
    a=[x for x in v if math.isfinite(x)]
    return st.mean(a) if a else math.nan
def sd(v):
    a=[x for x in v if math.isfinite(x)]
    return st.stdev(a) if len(a)>1 else math.nan
def write_csv(p,rows):
    with p.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

runs=[]; problems=[]; analysis_source_sets=[]
for network,scenarios in [('WiFi',('S1','S2','S3')),('5G_SSL',('S1','S2'))]:
    netdir='01_wifi_lan' if network=='WiFi' else '02_5g_smartvpn'
    for scenario in scenarios:
        strategies=('adaptive_lk','always_local_npu','always_remote_lk')+(
            ('always_remote_senza_lk',) if network=='WiFi' and scenario=='S1' else ())
        for strategy in strategies:
            for rep in ('rep_01','rep_02','rep_03'):
                path=ROOT/netdir/next(x.name for x in (ROOT/netdir).iterdir() if x.name.startswith(scenario+'_'))/strategy/rep
                zipfiles=[p for p in path.glob('*.zip') if p.stat().st_size>1_000_000]
                key=(network,scenario,strategy,rep)
                if len(zipfiles)!=1:
                    problems.append((key,f'acquisition ZIP count {len(zipfiles)}'));continue
                source=zipfiles[0]
                analysis=path/(source.stem+'_analysis')
                missing=[n for n in REQUIRED if not io_path(analysis/n).is_file()]
                if missing:problems.append((key,'missing '+','.join(missing)));continue
                try:
                    manifest=read_json(analysis/'analysis_manifest.json')
                    metric=read_csv(analysis/'run_metrics.csv')
                    gt=read_csv(analysis/'annotation_template.csv')
                    score=read_csv(analysis/'annotated_visible_quality.csv')
                    byclass=read_csv(analysis/'annotated_quality_by_class.csv')
                    with io_path(analysis/'annotated_quality_summary.csv').open(encoding='utf-8-sig',newline='') as h:
                        summary=list(csv.reader(h))
                    sha=digest(source)
                    if not manifest.get('quality_scored'):raise ValueError('quality_scored false')
                    if not any(x['sha256']==sha for x in manifest['source_archives']):raise ValueError('source hash mismatch')
                    annotation_hashes=list(manifest['annotation_csvs_sha256'].values())
                    if annotation_hashes != [digest(analysis/'annotation_template.csv')]:
                        raise ValueError('annotation hash mismatch')
                    if len(metric)!=1 or metric[0]['zip_sha256']!=sha:raise ValueError('run metrics mismatch')
                    if len(gt)==0 or len({x['sampleIndex'] for x in gt})!=20:raise ValueError('GT coverage !=20')
                    if len(score)!=20 or len({x['sampleIndex'] for x in score})!=20:raise ValueError('scored coverage !=20')
                    if {x['sampleIndex'] for x in score}!={x['sampleIndex'] for x in gt}:raise ValueError('GT/score samples differ')
                    if any(x['run']!=metric[0]['run'] for x in score):raise ValueError('score run key mismatch')
                    if len(byclass)!=4 or {x['class'] for x in byclass}!=set(CLASSES):raise ValueError('class summary incomplete')
                    if len(summary)!=4 or summary[3][0]!=metric[0]['run'] or int(summary[3][1])!=20:
                        raise ValueError('quality summary count/key mismatch')
                    if len(read_csv(analysis/'attempts.csv'))!=int(metric[0]['attempts']):raise ValueError('attempt count mismatch')
                    if len(read_csv(analysis/'routing_decisions.csv'))!=int(metric[0]['decision_samples']):raise ValueError('decision count mismatch')
                    if any(not math.isfinite(f(s['macro_f1'])) for s in score):raise ValueError('nonfinite macro F1')
                    for c in CLASSES:
                        row=next(x for x in byclass if x['class']==c)
                        for k in ('tp','fp','fn'):
                            if int(row[k])!=sum(int(s[k+'_'+c]) for s in score):raise ValueError(f'{c} {k} mismatch')
                    if abs(f(summary[3][2])-mean([f(s['macro_f1']) for s in score]))>1e-8:raise ValueError('macro F1 summary mismatch')
                    if any(s['route'] not in ('LOCAL','REMOTE') for s in score):raise ValueError('invalid visible segment')
                    m=metric[0];duration=f(m['duration_s']);by={x['class']:x for x in byclass}
                    out=dict(network=network,scenario=scenario,strategy=strategy,replicate=rep,run=m['run'],
                        annotated_images=20,duration_s=duration,macro_f1_mean=mean([f(s['macro_f1']) for s in score]),
                        gloves_image_f1_mean=mean([f(s['f1_gloves']) for s in score]),
                        gloves_tp=int(by['gloves']['tp']),gloves_fp=int(by['gloves']['fp']),gloves_fn=int(by['gloves']['fn']),
                        gloves_recall=f(by['gloves']['recall']),helmet_recall=f(by['helmet']['recall']),
                        vest_recall=f(by['safety_vest']['recall']),person_recall=f(by['person']['recall']),
                        success_fps=f(m['success_fps']),success_fraction=f(m['success_fraction']),
                        remote_route_fraction=f(m['remote_route_fraction']),
                        remote_attempts_per_min=f(m['remote_attempts_per_min']),
                        successful_remote_payload_mib=f(m['successful_remote_payload_mib']),
                        remote_payload_mib_per_min=f(m['successful_remote_payload_mib'])*60/duration,
                        publication_ms_median=f(m['publication_ms_median']),
                        visible_source_age_ms_median=f(m['visible_source_age_ms_median']),
                        whole_device_mwh=f(m['whole_device_mwh']),
                        local_sha=m['local_sha'],remote_sha=m['remote_sha'],classes=m['classes'],
                        fps_config=m['fps_config'],quality_config=m['quality_config'],jpeg_config=m['jpeg_config'],
                        lk_enabled=m['lk_enabled'],adaptive_exploratory=m['adaptive_exploratory'],zip_sha256=sha)
                    runs.append(out)
                    analysis_source_sets.append(manifest['analysis_sources_sha256'])
                except Exception as e:problems.append((key,str(e)))
print('runs',len(runs),'problems',len(problems))
for k,p in problems:print('PROBLEM',k,p)
if problems or len(runs)!=48:raise SystemExit('Audit failed; no aggregation written')
if any(s!=analysis_source_sets[0] for s in analysis_source_sets):
    raise SystemExit('Analysis source versions differ across runs')
if len({r['local_sha'] for r in runs})!=1 or len({r['remote_sha'] for r in runs if r['remote_sha']})!=1:
    raise SystemExit('Model identity differs across runs')
if any(bool(r['remote_sha']) == (r['strategy']=='always_local_npu') for r in runs):
    raise SystemExit('Remote model metadata missing or unexpected')

# Fixed experimental configuration checks, including the deliberate no-LK control.
for r in runs:
    if r['fps_config']!='30' or r['quality_config']!='720p' or r['jpeg_config']!='80' or r['adaptive_exploratory']!='False':
        raise SystemExit(f'Configuration mismatch: {r["network"]} {r["scenario"]} {r["strategy"]} {r["replicate"]}')
    if r['lk_enabled']!=str(r['strategy'] in ('adaptive_lk','always_remote_lk')):
        raise SystemExit(f'LK mismatch: {r["network"]} {r["scenario"]} {r["strategy"]} {r["replicate"]}')

GROUP_FIELDS=('macro_f1_mean','gloves_recall','gloves_fp','helmet_recall','remote_payload_mib_per_min',
              'remote_attempts_per_min','remote_route_fraction','success_fps','publication_ms_median',
              'visible_source_age_ms_median')
groups=[]
for key in sorted({(r['network'],r['scenario'],r['strategy']) for r in runs}):
    subset=[r for r in runs if (r['network'],r['scenario'],r['strategy'])==key]
    row=dict(zip(('network','scenario','strategy'),key),n=len(subset))
    for field in GROUP_FIELDS:
        vals=[r[field] for r in subset]
        row[field+'_mean']=mean(vals);row[field+'_sd']=sd(vals)
    groups.append(row)

comparisons=[]
for network,scenario in sorted({(r['network'],r['scenario']) for r in runs}):
    for comparator in ('always_local_npu','always_remote_lk')+(
        ('always_remote_senza_lk',) if network=='WiFi' and scenario=='S1' else ()):
        pairs=[]
        for rep in ('rep_01','rep_02','rep_03'):
            a=next(r for r in runs if (r['network'],r['scenario'],r['strategy'],r['replicate'])==(network,scenario,'adaptive_lk',rep))
            b=next(r for r in runs if (r['network'],r['scenario'],r['strategy'],r['replicate'])==(network,scenario,comparator,rep))
            pairs.append((a,b))
        row=dict(network=network,scenario=scenario,adaptive_vs=comparator,n=3,
                 pairing='replicate slot only; separate acquisitions, not paired frames')
        for field in ('macro_f1_mean','gloves_recall','gloves_fp','helmet_recall',
                      'remote_payload_mib_per_min','remote_attempts_per_min','success_fps'):
            diffs=[a[field]-b[field] for a,b in pairs]
            row[field+'_difference_mean']=mean(diffs);row[field+'_difference_sd']=sd(diffs)
        row['payload_reduction_pct_vs_comparator']=100*(1-mean([a['remote_payload_mib_per_min'] for a,b in pairs])/
            mean([b['remote_payload_mib_per_min'] for a,b in pairs])) if comparator!='always_local_npu' else math.nan
        comparisons.append(row)

OUT.mkdir(parents=True,exist_ok=True)
write_csv(OUT/'run_level.csv',runs)
write_csv(OUT/'group_summary.csv',groups)
write_csv(OUT/'comparisons.csv',comparisons)
print('saved',OUT)
