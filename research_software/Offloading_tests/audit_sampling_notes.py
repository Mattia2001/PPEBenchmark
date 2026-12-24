"""Read-only validation of operator phase notes against original ZIP records."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ['inizio allontanamento', 'arrivo lontano', 'inizio avvicinamento',
          'arrivo vicino', "uscita dall'inquadratura"]


def main():
    sources = json.loads((ROOT / '91_analisi_confronti/segments_2026-12-04/sources.json').read_text())
    results = []
    for source in sources:
        path = ROOT / source['path']
        notes = path.parent / 'indicazioni_sampling.txt'
        row = dict(run=str(path.parent.relative_to(ROOT)), errors=[], warnings=[], boundaries=[])
        results.append(row)
        if not notes.is_file():
            row['errors'].append('Missing notes file')
            continue
        data = notes.read_bytes()
        row['notes_sha256'] = hashlib.sha256(data).hexdigest()
        fields = {}
        for line in data.decode('utf-8-sig').splitlines():
            if not line.strip():
                continue
            if ':' not in line:
                row['errors'].append('Unrecognized line: ' + line)
                continue
            key, value = line.split(':', 1)
            key = key.strip().lower().replace('\u2019', "'")
            if key in fields:
                row['errors'].append('Duplicate field: ' + key)
            fields[key] = value.strip()
        expected = {'rete': 'WiFi' if source['network'] == '01_wifi_lan' else '5G+SSL',
                    'scenario': source['scenario'], 'strategia': source['strategy'],
                    'replica': source['replicate']}
        for key, value in expected.items():
            if fields.get(key, '').casefold() != value.casefold():
                row['errors'].append(f'{key}: expected {value}, got {fields.get(key)}')
        for key, default in [('disturbi', 'nessuno'), ('incertezze', 'nessuna')]:
            if not fields.get(key):
                row['errors'].append('Missing field: ' + key)
            elif fields[key].lower() != default:
                row['warnings'].append(key + ': ' + fields[key])
        if not path.is_file():
            row['errors'].append('Missing original ZIP')
            continue
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            metadata = json.loads(archive.read('metadata.json'))
            if metadata['acquisitionId'] != source['acquisition_id']:
                row['errors'].append('Acquisition ID mismatch')
            decisions = [json.loads(line) for line in archive.read('routing_decisions.jsonl').splitlines() if line.strip()]
            images = {}
            for name in names:
                match = re.fullmatch(r'images/decision_(\d+)\.jpg', name)
                if match:
                    images.setdefault(int(match[1]), []).append(name)
            by_ref = {}
            for decision in decisions:
                if decision.get('imageReference'):
                    by_ref.setdefault(decision['imageReference'], []).append(decision)
            row['available_images'] = sum(map(len, images.values()))
            for label in LABELS:
                value = fields.get(label, '')
                match = re.fullmatch(r'decision_(\d+)\.jpg', value)
                if not match:
                    row['errors'].append(f'Invalid boundary {label}: {value}')
                    continue
                number = int(match[1])  # Leading zeros only; never truncate nonzero digits.
                matches = images.get(number, [])
                if len(matches) != 1:
                    row['errors'].append(f'{label}: {number} has {len(matches)} matching JPEGs')
                    continue
                ref = matches[0]
                records = by_ref.get(ref, [])
                if len(records) != 1:
                    row['errors'].append(f'{label}: {ref} has {len(records)} decision records')
                    continue
                payload = archive.read(ref)  # CRC check of every referenced boundary image.
                if not payload.startswith(b'\xff\xd8'):
                    row['errors'].append('Invalid JPEG signature: ' + ref)
                decision = records[0]
                row['boundaries'].append(dict(label=label, original=value, normalized=ref,
                    padding_normalized=value != Path(ref).name, sample_index=decision['sampleIndex'],
                    elapsed_ns=decision['decisionElapsedNs'],
                    seconds=(decision['decisionElapsedNs']-metadata['sessionStartElapsedNs'])/1e9))
            boundaries = row['boundaries']
            if len(boundaries) == 5:
                times = [b['elapsed_ns'] for b in boundaries]
                if not all(b > a for a, b in zip(times, times[1:])):
                    row['errors'].append('Phase boundaries not strictly increasing in time')
                counts = [sum(a <= d['decisionElapsedNs'] < b and d.get('imageReference') in names
                              for d in decisions) for a, b in zip(times, times[1:])]
                row['phase_candidates'] = dict(zip(['OUTBOUND', 'FAR', 'INBOUND', 'NEAR_FINAL'], counts))
                for phase, count, quota in zip(row['phase_candidates'], counts, [8, 2, 8, 2]):
                    if count < quota:
                        row['warnings'].append(f'{phase}: {count} images < pilot quota {quota}')
    actual_notes = {str(p.parent.relative_to(ROOT)) for network in ['01_wifi_lan', '02_5g_smartvpn']
                    for p in (ROOT / network).rglob('indicazioni_sampling.txt')}
    expected_notes = {r['run'] for r in results}
    report = dict(expected_runs=len(sources), notes_found=len(actual_notes),
                  extra_notes=sorted(actual_notes-expected_notes),
                  missing_notes=sorted(expected_notes-actual_notes),
                  error_count=sum(len(r['errors']) for r in results),
                  warning_count=sum(len(r['warnings']) for r in results),
                  normalized_padding_count=sum(b['padding_normalized'] for r in results for b in r['boundaries']),
                  checked_boundaries=sum(len(r['boundaries']) for r in results), runs=results)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
