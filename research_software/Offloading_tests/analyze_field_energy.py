"""Audit whole-device discharge and compare strategies; do not modify acquisitions."""
from collections import defaultdict
from pathlib import Path
import csv, json, math, statistics as stats, zipfile

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'90_protocollo_e_ground_truth/annotazioni/phase_sampling_960_v1_2026-12-07/manifest_960.json'
OUT=ROOT/'91_analisi_confronti/energy_2026-12-10'

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def write(path, data):
    with path.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
assert len(manifest['runs'])==48
out=[]
for run in manifest['runs']:
    archive=ROOT/run['path']
    analysis=archive.parent/(archive.stem+'_analysis')
    # Windows long paths are handled by the \?\ prefix.
    win=lambda p:Path('\\\\?\\'+str(p.resolve())) if __import__('os').name=='nt' else p
    metric=rows(win(analysis/'run_metrics.csv'))[0]
    with zipfile.ZipFile(win(archive)) as z:
        battery=[json.loads(line) for line in z.read('battery_samples.jsonl').splitlines() if line.strip()]
    t=[int(b['sampleElapsedRealtimeMs']) for b in battery]
    current=[float(b['batteryCurrentNowMicroAmps']) for b in battery]
    voltage=[float(b['batteryVoltageMilliVolts']) for b in battery]
    assert len(battery)>=2 and all(b['batteryPlugged']==0 and b['batteryStatus']==3 for b in battery)
    assert all(v<=0 for v in current) and all(v>0 for v in voltage) and all(b>a for a,b in zip(t,t[1:]))
    duration=float(metric['duration_s']);span_s=(t[-1]-t[0])/1000
    energy=float(metric['whole_device_mwh'])
    assert math.isfinite(energy) and abs(span_s-duration)<1.5
    power_w=energy*3.6/span_s
    out.append(dict(network='WiFi' if run['network']=='01_wifi_lan' else '5G_SSL',scenario=run['scenario'],
                    strategy=run['strategy'],replicate=run['replicate'],acquisition_id=run['acquisition_id'],
                    duration_s=duration,battery_span_s=span_s,battery_samples=len(battery),
                    battery_start_pct=battery[0]['batteryLevel'],battery_end_pct=battery[-1]['batteryLevel'],
                    battery_start_temp_c=battery[0]['batteryTemperature'],battery_end_temp_c=battery[-1]['batteryTemperature'],
                    energy_mwh=energy,mean_whole_device_power_w=power_w,
                    remote_route_fraction=metric['remote_route_fraction'],
                    remote_attempts_per_min=metric['remote_attempts_per_min'],success_fps=metric['success_fps']))
assert len(out)==48

grouped=defaultdict(list)
for r in out:grouped[(r['network'],r['scenario'],r['strategy'])].append(r)
groups=[]
for key, rs in sorted(grouped.items()):
    row=dict(zip(('network','scenario','strategy'),key),n=len(rs))
    for field in ('mean_whole_device_power_w','energy_mwh','duration_s','battery_start_temp_c','battery_end_temp_c','remote_route_fraction','remote_attempts_per_min','success_fps'):
        vals=[float(r[field]) for r in rs]
        row[field+'_mean']=stats.mean(vals);row[field+'_sd']=stats.stdev(vals)
    groups.append(row)

comp=[]
for network,scenario in sorted({(r['network'],r['scenario']) for r in out}):
    subset={r['strategy']:[r0 for r0 in out if (r0['network'],r0['scenario'],r0['strategy'])==(network,scenario,r['strategy'])] for r in out if (r['network'],r['scenario'])==(network,scenario)}
    a=stats.mean(r['mean_whole_device_power_w'] for r in subset['adaptive_lk'])
    for strategy in ('always_local_npu','always_remote_lk'):
        b=stats.mean(r['mean_whole_device_power_w'] for r in subset[strategy])
        comp.append(dict(network=network,scenario=scenario,adaptive_vs=strategy,
                         adaptive_power_w=a,comparator_power_w=b,
                         difference_w=a-b,difference_pct_of_comparator=100*(a/b-1)))

OUT.mkdir(parents=True,exist_ok=True)
write(OUT/'run_energy.csv',out);write(OUT/'group_energy.csv',groups);write(OUT/'comparisons.csv',comp)
print('runs',len(out),'samples',sum(r['battery_samples'] for r in out),'span mismatch max s',max(abs(r['battery_span_s']-r['duration_s']) for r in out))
