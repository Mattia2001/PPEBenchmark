"""Audit individual analysis outputs and descriptive run-level summaries.

Original ZIPs and individual analysis directories are never modified.
"""
import collections
import csv
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '91_analisi_confronti' / 'global_2026-12-04'
OUT.mkdir(exist_ok=True)
REQUIRED = ['analysis_manifest.json', 'attempts.csv', 'routing_decisions.csv',
            'run_metrics.csv', 'annotation_template.csv', 'policy_timeline.png',
            'policy_timeline.svg', 'resources_timeline.png', 'alignment_contact_sheet.png']
records = []
for network in ('01_wifi_lan', '02_5g_smartvpn'):
    for path in sorted((ROOT / network).rglob('*.zip')):
        parts = path.relative_to(ROOT).parts
        reps = [p for p in parts if p in ('rep_01', 'rep_02', 'rep_03')]
        if not reps:
            continue
        analysis = path.with_name(path.stem + '_analysis')
        row = dict(path=str(path.relative_to(ROOT)), network=network, scenario=parts[1][:2],
                   strategy=parts[2], replicate=reps[0], problems=[], warnings=[])
        row['missing_files'] = [name for name in REQUIRED if not (analysis/name).is_file()]
        if row['missing_files']:
            row['problems'].append('Missing analysis outputs')
        try:
            digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
            with zipfile.ZipFile(path) as z:
                m = json.loads(z.read('metadata.json'))
                row['acquisition_id'] = m['acquisitionId']
                c = m['configuration']
            row['sha256'] = digest
            manifest = json.loads((analysis/'analysis_manifest.json').read_text(encoding='utf-8'))
            if not any(x['sha256']==digest and x['acquisitionId']==row['acquisition_id']
                       for x in manifest['source_archives']):
                row['problems'].append('Manifest does not match current ZIP')
            with (analysis/'run_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
                metrics = list(csv.DictReader(stream))
            if len(metrics)!=1:
                row['problems'].append('Expected one row in run_metrics.csv')
            metric = next((x for x in metrics if x['zip_sha256']==digest), None)
            if metric is None:
                row['problems'].append('Metrics do not match current ZIP')
                metric = {}
            row['metrics'] = metric
            for name,countfield in [('attempts.csv','attempts'),('routing_decisions.csv','decision_samples')]:
                with (analysis/name).open(encoding='utf-8-sig',newline='') as stream:
                    count = sum(1 for _ in csv.DictReader(stream))
                if metric and count!=int(float(metric[countfield])):
                    row['problems'].append(name+' row count mismatch')
            if metric.get('link') != network[3:]:
                row['warnings'].append('CSV link label differs; global grouping uses canonical directory')
            if metric.get('scenario') != row['scenario'] or metric.get('replicate') != reps[0][4:]:
                row['problems'].append('Scenario/replicate label mismatch')
            if c.get('remoteModelId') not in (None,'yolo26n-ppe-v2-960'):
                row['problems'].append('Off-protocol remote model')
            if c.get('adaptiveExploratory'):
                row['problems'].append('Exploratory configuration')
            row['analysis_source_hashes'] = manifest.get('analysis_sources_sha256')
            row['quality_scored'] = manifest.get('quality_scored')
        except Exception as e:
            row['problems'].append(repr(e))
        records.append(row)
        print(row['path'], 'OK' if not row['problems'] else row['problems'], flush=True)

keys = [(r['network'],r['scenario'],r['strategy'],r['replicate']) for r in records]
expected = []
for network,scenarios in [('01_wifi_lan',('S1','S2','S3')),('02_5g_smartvpn',('S1','S2'))]:
    for s in scenarios:
        strategies = ['adaptive_lk','always_local_npu','always_remote_lk']
        if network=='01_wifi_lan' and s=='S1': strategies.append('always_remote_senza_lk')
        expected.extend((network,s,t,r) for t in strategies for r in ('rep_01','rep_02','rep_03'))
missing = [x for x in expected if x not in keys]
duplicates = [k for k,n in collections.Counter(keys).items() if n>1]
ids = [r.get('acquisition_id') for r in records if r.get('acquisition_id')]
duplicate_ids = [k for k,n in collections.Counter(ids).items() if n>1]
fields = ['success_fps','remote_route_fraction','switches','publication_ms_median',
          'publication_ms_p95','remote_rtt_ms_median','visible_source_age_ms_median',
          'visible_lk_applied_fraction','whole_device_mwh','duration_s']
groups = collections.defaultdict(list)
for r in records:
    # Missing annotation templates/visual checks do not invalidate existing,
    # hash-matched operational metrics. Keep incompleteness visible separately.
    if not [p for p in r['problems'] if p!='Missing analysis outputs'] and r.get('metrics'):
        groups[(r['network'],r['scenario'],r['strategy'])].append(r)
summaries = []
for key,group in sorted(groups.items()):
    summary = dict(network=key[0],scenario=key[1],strategy=key[2],n=len(group),statistics={})
    for field in fields+['mean_device_power_mw','jpeg_mib_per_min']:
        vals = []
        for r in group:
            m = r['metrics']
            try:
                v = float(m['whole_device_mwh'])*3600/float(m['duration_s']) if field=='mean_device_power_mw' else float(m['successful_remote_payload_mib'])*60/float(m['duration_s']) if field=='jpeg_mib_per_min' else float(m[field])
                if math.isfinite(v): vals.append(v)
            except (ValueError, KeyError, ZeroDivisionError): pass
        summary['statistics'][field] = dict(n=len(vals),mean=statistics.mean(vals) if vals else None,
            sd=statistics.stdev(vals) if len(vals)>1 else None,min=min(vals) if vals else None,max=max(vals) if vals else None)
    summaries.append(summary)
result = dict(records=records,missing_slots=missing,duplicate_slots=duplicates,duplicate_acquisition_ids=duplicate_ids,summaries=summaries)
(OUT/'inventory_and_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
lines = ['# Audit delle analisi e prima sintesi operativa — 4 dicembre 2026','',
 f'ZIP nelle cartelle core: {len(records)}; slot mancanti: {len(missing)}; slot duplicati: {len(duplicates)}; ID duplicati: {len(duplicate_ids)}.',
 f'Cartelle complete per tutti i derivati richiesti: {sum(not r["problems"] for r in records)}.',
 f'Run con tabelle operative aggregabili: {sum(s["n"] for s in summaries)}.', '',
 'Raggruppamento da directory canoniche, non dal campo link CSV (che può essere unspecified).',
 'Statistiche descrittive fra run, stesso peso per ciascuna replica. Nessun test di significatività.', '',
 '| Rete | Scenario | Strategia | n | Successi/s | Pubblicazione mediana ms | RTT remoto mediano ms | Età sorgente mediana ms | Quota REMOTE |',
 '|---|---|---|---:|---:|---:|---:|---:|---:|']
for s in summaries:
    stats=s['statistics']
    def fmt(f):
        v=stats[f]['mean']
        return f'{v:.2f}' if v is not None else 'n.d.'
    lines.append('| '+' | '.join([s['network'],s['scenario'],s['strategy'],str(s['n'])]+[fmt(f) for f in ['success_fps','publication_ms_median','remote_rtt_ms_median','visible_source_age_ms_median','remote_route_fraction']])+' |')
lines += ['', '## Problemi per run','']
for r in records:
    if r['problems']: lines.append(f'- {r["path"]}: '+ '; '.join(r['problems'])+'; mancanti: '+', '.join(r['missing_files']))
lines += ['', '## Limiti e osservazioni dell’operatore','',
 'L’operatore riferisce uscita dall’inquadratura per fermare la sessione, con aumento finale di P(REMOTE).',
 'Non si eliminano automaticamente quei campioni: servono confini verificati su immagini e applicati con criterio uniforme. Gli output attuali coprono la sessione completa.',
 'Assenza di detection non dimostra assenza di persone: occlusioni e falsi negativi restano possibili.',
 'La percentuale LK applicato su tutti i tick include i tick LOCAL e non misura da sola il successo del tracker sui tick REMOTE.',
 'LK/no-LK: confronto disponibile solo S1 Wi-Fi, tra acquisizioni diverse; non isolare causalmente il tracker dal solo FPS.',
 'Le due baseline locali cellulari rep_01 avevano VPN spenta. Durate e traiettorie non sono identiche.',
 'I CSV responseBytes e payload JPEG non rappresentano necessariamente i byte sul filo comprensivi di VPN/retransmission.',
 'Qualità, recall e vantaggio rispetto alle baseline non sono stimabili senza GT. La freshness non è accuratezza.',
 'Il degrado cellulare+SmartVPN non identifica causalmente TCP-over-TCP, finestra TCP o finestra/limite di ammissione del router. Servono catture e prove controllate.',
 'Una media di mediane per run non è la mediana dei frame complessivi. Deviazioni standard e range sono nel JSON.', '']
(OUT/'OVERVIEW.md').write_text('\n'.join(lines),encoding='utf-8')
print('SUMMARY',len(records),'valid',sum(not r['problems'] for r in records),'missing',missing,'duplicates',duplicates)
