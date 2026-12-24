"""Pilot only: operator-specified phase boundaries, no prediction-based selection."""
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'01_wifi_lan/S1_scena_A_allPPE_andata_ritorno/adaptive_lk/rep_01'
NOTES=RUN/'indicazioni_sampling.txt'
OUT=RUN/'sampling_pilot_20_v1'
OUT.mkdir(exist_ok=True)
if (OUT/'manifest.csv').exists():raise FileExistsError('Pilot already exists; preserve reviewed manifest')
text=NOTES.read_text(encoding='utf-8-sig')
lines={line.split(':',1)[0].strip().lower():line.split(':',1)[1].strip() for line in text.splitlines() if ':' in line}
labels=['inizio allontanamento','arrivo lontano','inizio avvicinamento','arrivo vicino',"uscita dall'inquadratura"]
refs=[]
for label in labels:
    match=re.fullmatch(r'decision_[0-9]{6}\.jpg',lines[label])
    if not match:raise ValueError('Unrecognized boundary: '+label)
    refs.append('images/'+match.group(0))
zip_path=next(RUN.glob('*.zip'))
with zip_path.open('rb') as stream:zip_hash=hashlib.file_digest(stream,'sha256').hexdigest()
with zipfile.ZipFile(zip_path) as z:
    metadata=json.loads(z.read('metadata.json'));start=metadata['sessionStartElapsedNs']
    decisions=[json.loads(line) for line in z.read('routing_decisions.jsonl').splitlines() if line.strip()]
    by_ref={x.get('imageReference'):x for x in decisions if x.get('imageReference')}
    boundaries=[(by_ref[ref]['decisionElapsedNs']-start)/1e9 for ref in refs]
    if not all(b>a for a,b in zip(boundaries,boundaries[1:])):raise ValueError('Non-monotonic phases')
    specs=[('OUTBOUND',8),('FAR',2),('INBOUND',8),('NEAR_FINAL',2)]
    rows=[];phase_info=[]
    for i,(phase,count) in enumerate(specs):
        left,right=boundaries[i:i+2]
        candidates=[x for x in decisions if x.get('imageReference') in by_ref and
                    left <= (x['decisionElapsedNs']-start)/1e9 < right]
        if len(candidates)<count:raise ValueError(f'{phase}: {len(candidates)} candidates < {count}')
        available=list(candidates)
        phase_info.append(dict(phase=phase,start_image=refs[i],end_image_exclusive=refs[i+1],
            start_s=left,end_s=right,duration_s=right-left,candidate_count=len(candidates),selected_count=count))
        for n in range(count):
            target=left+(n+.5)*(right-left)/count
            pick=min(available,key=lambda x:(abs((x['decisionElapsedNs']-start)/1e9-target),x['decisionElapsedNs'],x['sampleIndex']))
            available.remove(pick)
            ref=pick['imageReference'];data=z.read(ref)
            destination=OUT/Path(ref).name
            destination.write_bytes(data)
            rows.append(dict(acquisition_id=metadata['acquisitionId'],source_zip=zip_path.name,
                source_zip_sha256=zip_hash,notes_file=NOTES.name,
                notes_sha256=hashlib.sha256(NOTES.read_bytes()).hexdigest(),phase=phase,
                phase_start_s=left,phase_end_exclusive_s=right,phase_duration_s=right-left,
                phase_candidates=len(candidates),phase_selected=count,
                sample_index=pick['sampleIndex'],image_reference=ref,exported_image=destination.name,
                image_sha256=hashlib.sha256(data).hexdigest(),elapsed_s=(pick['decisionElapsedNs']-start)/1e9,
                target_elapsed_s=target,selection_rule='closest_available_to_equal_phase_subinterval_midpoint',
                phase_time_weight_per_sample=(right-left)/(boundaries[-1]-boundaries[0])/count,
                status='PILOT_NOT_FROZEN'))
    rows.sort(key=lambda x:x['elapsed_s'])
    assert len(rows)==20 and len({r['sample_index'] for r in rows})==20
    assert abs(sum(r['phase_time_weight_per_sample'] for r in rows)-1)<1e-10
    with (OUT/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'phase_boundaries.json').write_text(json.dumps(phase_info,indent=2),encoding='utf-8')
    # Review contact sheet, original exported JPEGs remain byte-identical.
    sheet=Image.new('RGB',(5*220,4*310),'white');draw=ImageDraw.Draw(sheet)
    for j,row in enumerate(rows):
        im=Image.open(io.BytesIO(z.read(row['image_reference']))).convert('RGB')
        im=ImageOps.contain(im,(210,270))
        x=(j%5)*220;y=(j//5)*310
        sheet.paste(im,(x+(220-im.width)//2,y))
        draw.text((x+4,y+272),row['exported_image'],fill='black')
        draw.text((x+4,y+288),f"{row['phase']} / {row['elapsed_s']:.1f} s",fill='black')
    sheet.save(OUT/'contact_sheet.jpg',quality=90)
print(json.dumps(phase_info,indent=2));print(OUT)
