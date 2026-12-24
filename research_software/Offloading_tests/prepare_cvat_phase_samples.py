"""Freeze phase-balanced CVAT samples; never alter source exports or annotated pilot."""
import csv
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '90_protocollo_e_ground_truth/annotazioni/phase_sampling_960_v1_2026-12-07'
PHASES = [('OUTBOUND', 8), ('FAR', 2), ('INBOUND', 8), ('NEAR_FINAL', 2)]
LABELS = ['inizio allontanamento', 'arrivo lontano', 'inizio avvicinamento',
          'arrivo vicino', "uscita dall'inquadratura"]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def main():
    if (OUT / 'manifest_960.json').exists():
        raise FileExistsError('Refusing to overwrite existing freeze: ' + str(OUT))
    sources = json.loads((ROOT / '91_analisi_confronti/segments_2026-12-04/sources.json').read_text())
    assert len(sources) == 48
    plans = []
    required_bytes = 0
    for source in sources:
        path = ROOT / source['path']
        notes = path.parent / 'indicazioni_sampling.txt'
        fields = dict((k.strip().lower(), v.strip()) for k, v in
                      (line.split(':', 1) for line in notes.read_text(encoding='utf-8-sig').splitlines() if line.strip()))
        assert fields['scenario'] == source['scenario']
        assert fields['strategia'] == source['strategy']
        assert fields['replica'] == source['replicate']
        assert fields['rete'] == ('WiFi' if source['network'] == '01_wifi_lan' else '5G+SSL')
        assert fields['disturbi'] == 'nessuno' and fields['incertezze'] == 'nessuna'
        assert sha(path) == source['zip_sha256'], f'Source changed: {path}'
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read('metadata.json'))
            assert metadata['acquisitionId'] == source['acquisition_id']
            decisions = [json.loads(line) for line in archive.read('routing_decisions.jsonl').splitlines() if line.strip()]
            names = set(archive.namelist())
            records = [d for d in decisions if d.get('imageReference') in names]
            by_ref = {d['imageReference']: d for d in records}
            assert len(by_ref) == len(records)
            refs = []
            for label in LABELS:
                match = re.fullmatch(r'decision_(\d+)\.jpg', fields[label])
                assert match, (path, label)
                refs.append(f'images/decision_{int(match[1]):06d}.jpg')
            start = metadata['sessionStartElapsedNs']
            times = [(by_ref[r]['decisionElapsedNs'] - start) / 1e9 for r in refs]
            assert all(b > a for a, b in zip(times, times[1:]))
            rows = []
            for i, (phase, quota) in enumerate(PHASES):
                left, right = times[i:i+2]
                candidates = [d for d in records if left <= (d['decisionElapsedNs']-start)/1e9 < right]
                assert len(candidates) >= quota
                available = candidates.copy()
                for n in range(quota):
                    target = left + (n+.5)*(right-left)/quota
                    pick = min(available, key=lambda d: (abs((d['decisionElapsedNs']-start)/1e9-target),
                                                        d['decisionElapsedNs'], d['sampleIndex']))
                    available.remove(pick)
                    ref = pick['imageReference']
                    payload = archive.read(ref)
                    required_bytes += len(payload)
                    rows.append(dict(phase=phase, phase_start_s=left, phase_end_exclusive_s=right,
                        phase_candidates=len(candidates), phase_selected=quota, sample_index=pick['sampleIndex'],
                        image_reference=ref, exported_image=Path(ref).name,
                        image_sha256=hashlib.sha256(payload).hexdigest(),
                        elapsed_s=(pick['decisionElapsedNs']-start)/1e9, target_elapsed_s=target,
                        phase_time_weight_per_sample=(right-left)/(times[-1]-times[0])/quota))
            rows.sort(key=lambda r:r['elapsed_s'])
            assert len(rows) == len({r['image_reference'] for r in rows}) == 20
            assert abs(sum(r['phase_time_weight_per_sample'] for r in rows)-1) < 1e-10
        pilot = path.parent / 'sampling_pilot_20_v1'
        if pilot.exists():
            previous = list(csv.DictReader((pilot / 'manifest.csv').open(encoding='utf-8-sig')))
            assert [(r['exported_image'], r['image_sha256'], r['phase']) for r in rows] == [
                (r['exported_image'], r['image_sha256'], r['phase']) for r in previous]
            for r in rows:
                assert sha(pilot/r['exported_image']) == r['image_sha256']
            target_dir = pilot
        else:
            target_dir = path.parent / 'sampling_cvat_20_v1'
        network = 'WiFi' if source['network'] == '01_wifi_lan' else '5G_SSL'
        scene = 'scenaB' if source['scenario'] == 'S2' else 'scenaA'
        ppe = 'noGloves' if source['scenario'] == 'S3' else 'allPPE'
        task = f"{network}_{source['scenario']}_{scene}_{ppe}_{source['strategy']}_{source['replicate']}"
        plans.append(dict(**source, task_name=task, notes_sha256=sha(notes),
                          output_directory=str(target_dir.relative_to(ROOT)),
                          preserved_pilot=pilot.exists(), images=rows))
        print('PREFLIGHT', task, flush=True)
    assert sum(p['preserved_pilot'] for p in plans) == 1
    assert shutil.disk_usage(ROOT).free > required_bytes*2 + 200_000_000
    OUT.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        if plan['preserved_pilot']:
            continue
        folder = ROOT / plan['output_directory']
        folder.mkdir(exist_ok=True)
        existing = list(folder.glob('*.zip'))
        assert len(existing) <= 1
        package = existing[0] if existing else folder / 'cvat_images.zip'
        if not existing:
            with zipfile.ZipFile(ROOT / plan['path']) as original, zipfile.ZipFile(package, 'x', compression=zipfile.ZIP_STORED) as target:
                for row in plan['images']:
                    payload = original.read(row['image_reference'])
                    assert hashlib.sha256(payload).hexdigest() == row['image_sha256']
                    target.writestr(row['exported_image'], payload)
        with zipfile.ZipFile(package) as verify:
            assert len(verify.namelist()) == 20 and verify.testzip() is None
            for row in plan['images']:
                assert hashlib.sha256(verify.read(row['exported_image'])).hexdigest() == row['image_sha256']
        plan['package_sha256'] = sha(package)
        plan['package'] = str(package.relative_to(ROOT))
        if (folder/'manifest.json').exists():
            assert json.loads((folder/'manifest.json').read_text(encoding='utf-8')) == plan
        else:
            dump(folder/'manifest.json', plan)
        print('READY', plan['task_name'], flush=True)
    dump(OUT/'manifest_960.json', dict(status='FROZEN', date='2026-12-07',
        selection_rule='closest_available_to_equal_phase_subinterval_midpoint',
        phase_quotas=dict(PHASES), total_images=960, runs=plans))
    lines = ['# Pacchetti CVAT — 7 dicembre 2026', '',
             '48 task, 20 immagini ciascuno. Primo pilot gia annotato conservato senza modifiche.', '',
             'Caricare SOLO lo ZIP immagini indicato sotto nel task corrispondente; frame step 1, image quality 95.',
             'Label: helmet, safety_vest, gloves, person. Una box per ciascun guanto visibile.', '',
             '## Pacchetti da annotare', '']
    for p in plans:
        if p['preserved_pilot']:
            continue
        lines += [f"- **{p['task_name']}**: [ZIP immagini](<{(ROOT/p['package']).as_posix()}>)"]
    lines += ['', '## Protocollo', '',
              'Quote per task: 8 allontanamento, 2 lontano, 8 avvicinamento, 2 vicino finale.',
              'Intervalli semiaperti determinati dalle note dell\'operatore; escluso il frame di uscita e quelli successivi.',
              'Nessuna selezione basata sulle predizioni. Nessun ridimensionamento o ricodifica dei JPEG.',
              'I nomi originali sono conservati. Hash ZIP, note e immagini nel manifest_960.json.',
              'Le quote bilanciano le fasi, non il tempo: riportare metriche per fase e aggregati esplicitamente definiti.',
              'phase_time_weight_per_sample e un peso descrittivo di durata, non una probabilita di inclusione.',
              'Il manifest include il pilot gia annotato (stesse immagini, hash e fasi); nessuna nuova annotazione richiesta.',
              'Nessuna conferma visiva automatica dei confini: restano le indicazioni dell\'operatore.', '']
    (OUT/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print('COMPLETE', len(plans), 'runs;', sum(len(p['images']) for p in plans), 'images;',
          '47 new packages;', required_bytes, 'selected bytes', flush=True)


if __name__ == '__main__':
    main()
