"""Import the 48 CVAT image exports without modifying acquisition/CVAT ZIPs.

Produces one annotation_template.csv per acquisition, matching the existing
notebook schema. This does NOT establish prediction/image temporal alignment.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).parent
LABELS = {'person', 'helmet', 'safety_vest', 'gloves'}
FIELDS = ('acquisitionId','sampleIndex','imageReference','annotated','class_name','x1','y1','x2','y2')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def prepare(rep):
    manifest_path = rep / 'sampling_cvat_20_v1' / 'manifest.json'
    pilot = not manifest_path.exists()
    if pilot:
        manifest_path = rep / 'sampling_pilot_20_v1' / 'manifest.csv'
    if not manifest_path.exists():
        raise ValueError(f'{rep}: missing sample manifest')
    if pilot:
        with manifest_path.open(encoding='utf-8-sig', newline='') as f:
            entries = list(csv.DictReader(f))
        source_name = entries[0]['source_zip']
        expected_hash = entries[0]['source_zip_sha256']
        acquisition = entries[0]['acquisition_id']
    else:
        m = json.loads(manifest_path.read_text(encoding='utf-8'))
        entries = m['images']
        source_name = Path(m['path']).name
        expected_hash = m['zip_sha256']
        acquisition = m['acquisition_id']
    if len(entries) != 20:
        raise ValueError(f'{rep}: expected 20 manifest entries, got {len(entries)}')
    source = rep / source_name
    if sha(source) != expected_hash:
        raise ValueError(f'{rep}: acquisition ZIP hash differs from frozen manifest')
    exports = [p for p in rep.glob('*.zip') if p != source]
    if len(exports) != 1:
        raise ValueError(f'{rep}: expected one CVAT export, got {len(exports)}')
    with zipfile.ZipFile(exports[0]) as z:
        if z.testzip() is not None:
            raise ValueError(f'{rep}: corrupt CVAT ZIP')
        xml = ET.fromstring(z.read('annotations.xml'))
    job = xml.find('meta/job')
    images = xml.findall('image')
    labels = {n.text for n in job.findall('labels/label/name')}
    if len(images) != 20 or job.findtext('size') != '20' or labels != LABELS:
        raise ValueError(f'{rep}: incorrect CVAT job size/images/labels')
    by_name = {i.attrib['name']:i for i in images}
    if len(by_name) != 20 or set(by_name) != {e['exported_image'] for e in entries}:
        raise ValueError(f'{rep}: CVAT image names do not match frozen sample')
    with zipfile.ZipFile(source) as z:
        metadata = json.loads(z.read('metadata.json'))
        decisions = {int(json.loads(line)['sampleIndex']):json.loads(line)
                     for line in z.read('routing_decisions.jsonl').splitlines() if line.strip()}
    if metadata['acquisitionId'] != acquisition:
        raise ValueError(f'{rep}: acquisitionId mismatch')
    rows=[]
    for e in entries:
        idx = int(e['sample_index'])
        ref = e['image_reference']
        d = decisions[idx]
        if d.get('imageReference') != ref:
            raise ValueError(f'{rep}: imageReference mismatch at {idx}')
        im = by_name[e['exported_image']]
        w,h = int(im.attrib['width']),int(im.attrib['height'])
        boxes = im.findall('box')
        if not boxes:
            rows.append([acquisition,idx,ref,True,'','','','',''])
        for b in boxes:
            x1,y1,x2,y2 = (float(b.attrib[k]) for k in ('xtl','ytl','xbr','ybr'))
            if b.attrib['label'] not in LABELS or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError(f'{rep}: invalid CVAT box {idx}')
            rows.append([acquisition,idx,ref,True,b.attrib['label'],x1/w,y1/h,x2/w,y2/h])
    out = rep / (source.stem+'_analysis') / 'annotation_template.csv'
    return out,rows,job.findtext('id'),exports[0]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true',help='write CSVs after validating all 48 jobs')
    args=ap.parse_args()
    prepared=[]
    for network in ('01_wifi_lan','02_5g_smartvpn'):
        for rep in sorted((ROOT/network).rglob('rep_*')):
            if rep.is_dir() and rep.name in ('rep_01','rep_02','rep_03'):
                prepared.append((rep,*prepare(rep)))
    if len(prepared)!=48 or len({x[3] for x in prepared})!=48:
        raise ValueError(f'expected 48 unique CVAT jobs, found {len(prepared)}')
    print(f'Validated {len(prepared)} CVAT exports; {sum(len(x[2]) for x in prepared)} object/empty rows')
    for rep,out,rows,job,export in prepared:
        if args.write:
            io_out = Path('\\\\?\\' + str(out.resolve())) if os.name == 'nt' else out
            io_out.parent.mkdir(parents=True,exist_ok=True)
            if io_out.exists():
                with io_out.open(encoding='utf-8-sig',newline='') as f:
                    prior=list(csv.DictReader(f))
                if any(str(row.get('annotated','')).lower() in ('true','1','yes') for row in prior):
                    expected=[dict(zip(FIELDS,map(str,row))) for row in rows]
                    if prior != expected:
                        raise FileExistsError(f'Refusing to overwrite existing annotations: {out}')
                    print('UNCHANGED',job,out)
                    continue
            with io_out.open('w',encoding='utf-8',newline='') as f:
                writer=csv.writer(f);writer.writerow(FIELDS);writer.writerows(rows)
        print(('WROTE' if args.write else 'READY'),job,out)

if __name__=='__main__':
    main()
