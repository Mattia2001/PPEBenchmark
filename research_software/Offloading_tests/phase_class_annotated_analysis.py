"""Join frozen phase sampling with completed visible-quality scoring; never edit sources."""
from collections import defaultdict, Counter
from pathlib import Path
import csv, json, math, os, statistics as stats

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'90_protocollo_e_ground_truth/annotazioni/phase_sampling_960_v1_2026-12-07/manifest_960.json'
OUT=ROOT/'91_analisi_confronti/phase_class_2026-12-10'
CLASSES=('person','helmet','safety_vest','gloves')

def read_csv(path):
    path=Path('\\\\?\\'+str(path.resolve())) if os.name=='nt' else path
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def f1(tp,fp,fn):return 2*tp/(2*tp+fp+fn) if tp+fp+fn else math.nan
def recall(tp,fn):return tp/(tp+fn) if tp+fn else math.nan

manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
assert manifest['status']=='FROZEN' and len(manifest['runs'])==48
samples=[]; expected_phases=Counter({'OUTBOUND':8,'FAR':2,'INBOUND':8,'NEAR_FINAL':2})
for run in manifest['runs']:
    original=ROOT/run['path']
    analysis=original.parent/(original.stem+'_analysis')
    scored={int(r['sampleIndex']):r for r in read_csv(analysis/'annotated_visible_quality.csv')}
    ground=read_csv(analysis/'annotation_template.csv')
    person_area=defaultdict(list)
    for row in ground:
        if row['class_name']=='person':
            person_area[int(row['sampleIndex'])].append((float(row['x2'])-float(row['x1']))*(float(row['y2'])-float(row['y1'])))
    selected={int(r['sample_index']):r for r in run['images']}
    assert len(selected)==len(scored)==20 and set(selected)==set(scored)
    assert Counter(r['phase'] for r in selected.values())==expected_phases
    for index,item in selected.items():
        s=scored[index]
        assert s['imageReference']==item['image_reference'] and s['run'].startswith(run['acquisition_id'])
        area=max(person_area[index],default=math.nan)
        band='no_person' if math.isnan(area) else ('small_<3pct' if area<.03 else ('medium_3-10pct' if area<.10 else 'large_>=10pct'))
        base=dict(network='WiFi' if run['network']=='01_wifi_lan' else '5G_SSL',scenario=run['scenario'],
                  strategy=run['strategy'],replicate=run['replicate'],acquisition_id=run['acquisition_id'],
                  sample_index=index,phase=item['phase'],elapsed_s=item['elapsed_s'],
                  person_area=area,area_band=band,visible_route=s['route'],
                  visible_source_age_ms=s['visible_source_age_ms'],macro_f1=s['macro_f1'])
        for cls in CLASSES:
            base.update({k+'_'+cls:int(s[k+'_'+cls]) for k in ('tp','fp','fn')})
            base['f1_'+cls]=s['f1_'+cls]
        samples.append(base)

assert len(samples)==960
assert Counter(s['phase'] for s in samples)==Counter({'OUTBOUND':384,'FAR':96,'INBOUND':384,'NEAR_FINAL':96})

def aggregate(by):
    groups=defaultdict(list)
    for s in samples:groups[tuple(s[k] for k in by)].append(s)
    rows=[]
    for key,subset in sorted(groups.items()):
        row=dict(zip(by,key));row['n_images']=len(subset)
        row['n_person_gt']=sum(not math.isnan(float(s['person_area'])) for s in subset)
        row['person_area_median']=stats.median(float(s['person_area']) for s in subset if not math.isnan(float(s['person_area']))) if row['n_person_gt'] else math.nan
        row['macro_f1_image_mean']=stats.mean(float(s['macro_f1']) for s in subset)
        for cls in CLASSES:
            tp=sum(s['tp_'+cls] for s in subset);fp=sum(s['fp_'+cls] for s in subset);fn=sum(s['fn_'+cls] for s in subset)
            row.update({'tp_'+cls:tp,'fp_'+cls:fp,'fn_'+cls:fn,
                        'recall_'+cls:recall(tp,fn),'f1_'+cls:f1(tp,fp,fn)})
        rows.append(row)
    return rows

OUT.mkdir(parents=True,exist_ok=True)
write_csv(OUT/'sample_phase_area.csv',samples)
write_csv(OUT/'phase_class.csv',aggregate(('network','scenario','strategy','phase')))
write_csv(OUT/'phase_area_class.csv',aggregate(('network','scenario','strategy','phase','area_band')))
write_csv(OUT/'area_class.csv',aggregate(('network','scenario','strategy','area_band')))
print('samples',len(samples),'runs',len(manifest['runs']),'output',OUT)
