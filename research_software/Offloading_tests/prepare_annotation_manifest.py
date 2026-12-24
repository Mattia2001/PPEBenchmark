"""Deterministic, prediction-blind first-pass annotation sample; no ZIP edits."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'90_protocollo_e_ground_truth'/'annotazioni'/'sampling_v1_2026-12-04'
OUT.mkdir(parents=True,exist_ok=True)
sources=json.loads((ROOT/'91_analisi_confronti/segments_2026-12-04/sources.json').read_text())
N=12
all_candidates=[]; selected=[]; exclusions=[]
for source in sources:
    path=ROOT/source['path'].replace('\\','/')
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=source['zip_sha256']:raise ValueError('ZIP changed: '+str(path))
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('metadata.json'))
        assert meta['acquisitionId']==source['acquisition_id']
        start=meta['sessionStartElapsedNs'];duration=meta['sessionDurationElapsedMs']/1000
        decisions=[json.loads(line) for line in z.read('routing_decisions.jsonl').splitlines() if line.strip()]
        candidates=[]
        for d in decisions:
            t=(d['decisionElapsedNs']-start)/1e9
            base=dict(network=source['network'],scenario=source['scenario'],strategy=source['strategy'],
                replicate=source['replicate'],acquisition_id=source['acquisition_id'],
                source_zip_relative=source['path'].replace('\\','/'),source_zip_sha256=digest,
                sample_index=d['sampleIndex'],image_reference=d.get('imageReference') or '',
                elapsed_s=t,session_duration_s=duration)
            if not d.get('imageReference') or not 0<=t<duration:
                exclusions.append(dict(**base,reason='missing_image_or_outside_session'))
                continue
            # Selection eligibility depends only on time and JPEG availability.
            data=z.read(d['imageReference'])
            row=dict(**base,temporal_bin=min(int(t/duration*N)+1,N),
                image_sha256=hashlib.sha256(data).hexdigest(),image_bytes=len(data),
                selected=False,selection_rule='closest_to_bin_midpoint_then_earliest_time_then_sample_index',
                target_elapsed_s='',distance_from_target_s='',
                within_last_3_seconds=duration-t<=3,
                operator_presence_review='PENDING',physical_phase_review='PENDING',
                main_quality_eligibility_review='PENDING',review_notes='')
            candidates.append(row)
        for bin_id in range(1,N+1):
            group=[x for x in candidates if x['temporal_bin']==bin_id]
            if not group:raise ValueError(f'No eligible JPEG: {source["acquisition_id"]} bin {bin_id}')
            target=(bin_id-.5)*duration/N
            pick=min(group,key=lambda x:(abs(x['elapsed_s']-target),x['elapsed_s'],x['sample_index']))
            pick.update(selected=True,target_elapsed_s=target,distance_from_target_s=abs(pick['elapsed_s']-target))
            selected.append(dict(pick))
        all_candidates.extend(candidates)
assert len(sources)==48 and len(selected)==48*N
assert len({(x['acquisition_id'],x['sample_index']) for x in selected})==len(selected)
for name,rows in [('selected_frames_manifest.csv',selected),('all_available_frames.csv',all_candidates),('unavailable_frames.csv',exclusions)]:
    if not rows:continue
    target=OUT/name
    # Never overwrite manually reviewed manifests.
    if target.exists():raise FileExistsError(target)
    with target.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
summary=dict(version='sampling_v1_2026-12-04',runs=len(sources),samples_per_run=N,
    selected_count=len(selected),candidate_count=len(all_candidates),unavailable_count=len(exclusions),
    last_three_seconds_excluded=False,selected_in_last_three_seconds=sum(x['within_last_3_seconds'] for x in selected),
    status='PROVISIONAL_PENDING_BLIND_PRESENCE_AND_PHASE_REVIEW',
    selection_uses=['session_duration','decision_time','image_reference_availability'],
    selection_does_not_use=['pRemote','route','detections','confidence','visible_result_availability','quality_scores'],
    by_network={k:sum(x['network']==k for x in selected) for k in sorted({s['network'] for s in sources})})
(OUT/'sampling_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
