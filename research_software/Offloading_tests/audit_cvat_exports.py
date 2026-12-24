"""Read-only structural audit of the 48 field-study CVAT exports."""
from collections import Counter
from pathlib import Path
import json
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).parent
LABELS = {'person', 'helmet', 'safety_vest', 'gloves'}
records = []
issues = []
all_counts = Counter()
for rep in sorted(list((ROOT / '01_wifi_lan').rglob('rep_*')) + list((ROOT / '02_5g_smartvpn').rglob('rep_*'))):
    if not rep.is_dir() or not re.fullmatch(r'rep_\d+', rep.name):
        continue
    key = str(rep.relative_to(ROOT))
    exports = [p for p in rep.glob('*.zip') if p.stat().st_size < 1_000_000]
    samples = list((rep / 'sampling_cvat_20_v1').glob('*.zip'))
    samples += list((rep / 'sampling_pilot_20_v1').glob('*.zip'))
    if len(exports) != 1:
        issues.append((key, f'CVAT exports: {len(exports)}'))
        continue
    try:
        with zipfile.ZipFile(exports[0]) as z:
            if z.testzip() is not None:
                issues.append((key, 'corrupt export ZIP'))
            root = ET.fromstring(z.read('annotations.xml'))
    except Exception as exc:
        issues.append((key, f'XML invalid: {exc}'))
        continue
    images = root.findall('image')
    meta = root.find('meta/job')
    labels = {n.text for n in meta.findall('labels/label/name')} if meta is not None else set()
    if labels != LABELS:
        issues.append((key, f'labels {sorted(labels)}'))
    if len(images) != 20 or meta is None or meta.findtext('size') != '20':
        issues.append((key, f'image count {len(images)}, job size {meta.findtext("size") if meta is not None else None}'))
    names = [im.attrib.get('name') for im in images]
    if len(set(names)) != len(names):
        issues.append((key, 'duplicate image names'))
    pilot = rep / 'sampling_pilot_20_v1'
    if not samples and pilot.is_dir():
        package_names = {p.name for p in pilot.glob('decision_*.jpg')}
    elif len(samples) != 1:
        issues.append((key, f'image packages: {len(samples)}'))
        package_names = set()
    else:
        with zipfile.ZipFile(samples[0]) as z:
            package_names = {Path(n).name for n in z.namelist() if n.lower().endswith(('.jpg', '.jpeg', '.png'))}
    if set(names) != package_names:
        issues.append((key, f'name mismatch export-only={sorted(set(names)-package_names)} package-only={sorted(package_names-set(names))}'))
    counts = Counter()
    empty = 0
    max_gloves = 0
    for i, im in enumerate(images):
        if im.attrib.get('id') != str(i):
            issues.append((key, f'nonconsecutive image id at {i}'))
        w, h = int(im.attrib['width']), int(im.attrib['height'])
        boxes = im.findall('box')
        empty += not bool(boxes)
        if not boxes:
            print('EMPTY_IMAGE', key, im.attrib.get('name'))
        per = Counter()
        for box in boxes:
            label = box.attrib['label']
            counts[label] += 1
            per[label] += 1
            xy = [float(box.attrib[k]) for k in ('xtl', 'ytl', 'xbr', 'ybr')]
            if not (0 <= xy[0] < xy[2] <= w and 0 <= xy[1] < xy[3] <= h):
                issues.append((key, f'invalid/out-of-bounds box {i} {label} {xy} in {w}x{h}'))
        max_gloves = max(max_gloves, per['gloves'])
        if per['helmet'] > per['person'] + 1 or per['safety_vest'] > per['person'] + 1:
            issues.append((key, f'unusual PPE/person counts image {i}: {dict(per)}'))
    all_counts.update(counts)
    records.append({'key':key,'job':meta.findtext('id'),'images':len(images),'empty':empty,'boxes':sum(counts.values()),'counts':dict(counts),'max_gloves_frame':max_gloves})

print('EXPORTS', len(records), 'IMAGES', sum(r['images'] for r in records), 'BOXES', sum(r['boxes'] for r in records))
print('CLASSES', dict(all_counts))
print('JOBS_UNIQUE', len(set(r['job'] for r in records)))
print('EMPTY_IMAGES', sum(r['empty'] for r in records))
print('ISSUES', len(issues))
for key, reason in issues[:100]:
    print('ISSUE', key, reason)
print('EMPTY_BY_SET')
for r in records:
    if r['empty']:
        print(r['key'], r['empty'])
print('COUNT_RANGES')
for label in sorted(LABELS):
    values = [r['counts'].get(label,0) for r in records]
    print(label, min(values), statistics.median(values), max(values))
print('GLOVES_ZERO_SETS')
for r in records:
    if r['counts'].get('gloves',0) == 0:
        print(r['key'])
