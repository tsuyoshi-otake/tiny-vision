"""Check COCO subset integrity for reproducible training without distributing images."""
import json, csv, collections, statistics, hashlib
from pathlib import Path
from split import ROOT
from PIL import Image
rows = json.loads((ROOT / 'set.json').read_text())
assert len(rows) == 1224
assert len({r['id'] for r in rows}) == len({r['sha256'] for r in rows}) == len(rows)
assert len({g['id'] for r in rows for g in r['gt']}) == sum((len(r['gt']) for r in rows))
keys = ['image_id', 'sha256', 'n_instances', 'n_ignore', 'license_id', 'url', 'flickr']
entries = []
for r in rows:
    f = Path(r['file'])
    assert hashlib.sha256(f.read_bytes()).hexdigest() == r['sha256']
    with Image.open(f) as im:
        im.load()
        assert im.size == (r['width'], r['height'])
    entries.append([r['id'], r['sha256'], len(r['gt']), len(r['ignore']), r['license'], r['url'], r['flickr']])
ledger = Path(__file__).with_name('manifest.csv')
if ledger.exists():
    with ledger.open() as f:
        assert list(csv.reader(f)) == [keys] + [list(map(str, u)) for u in entries]
else:
    with ledger.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(keys)
        w.writerows(entries)
print('photos, selected, excluded', len(rows), sum((len(i['gt']) for i in rows)), sum((len(i['ignore']) for i in rows)))
print('licenses', collections.Counter((r['license'] for r in rows)))
print('median height', statistics.median((g['h'] for r in rows for g in r['gt'])))
