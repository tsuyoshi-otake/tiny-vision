"""Fetch the fixed COCO subset and verify all expected image checksums."""
from split import ROOT
import json, urllib.request as u, hashlib, time
from pathlib import Path
from PIL import Image
import io
from concurrent.futures import ThreadPoolExecutor

def fetch(o):
    f = Path(o['file'])
    errors = []
    for url in ['https://s3.amazonaws.com/images.cocodataset.org/train2017/' + f.name, o['url']]:
        try:
            if f.is_file():
                raw = f.read_bytes()
            else:
                with u.urlopen(url, timeout=14) as res:
                    raw = res.read()
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == 'JPEG' and im.size == (o['width'], o['height'])
                im.verify()
            if not f.exists():
                f.write_bytes(raw)
            o['sha256'] = hashlib.sha256(raw).hexdigest()
            return o
        except Exception as e:
            errors.append(str(e))
    print('error', o['id'], errors, flush=True)

def main():
    import argparse
    from order import order
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    rows = order()[:1224]
    (ROOT / 'train').mkdir(exist_ok=True)
    ledger = Path(__file__).with_name('manifest.csv')
    if ledger.exists():
        import csv
        with ledger.open() as f:
            expected = {int(r['image_id']): r['sha256'] for r in csv.DictReader(f)}
        selected = {o['id']: o for o in rows}
        rows = [selected[k] for k in expected]
    ready = []
    seen = set()
    start = time.time()
    with ThreadPoolExecutor(args.workers) as p:
        for n in range(0, len(rows), 72):
            for r in p.map(fetch, rows[n:n + 72]):
                if r is None:
                    raise OSError('Incomplete batch, rerun the same command')
                if ledger.exists():
                    assert r['sha256'] == expected[r['id']], r['id']
                if r['sha256'] in seen:
                    raise ValueError('Duplicate image')
                seen.add(r['sha256'])
                ready.append(r)
            print(len(ready), sum((len(x['gt']) for x in ready)), round(time.time() - start, 2), flush=True)
    out = ROOT / 'stage.json'
    out.write_text(json.dumps(ready, separators=(',', ':')))
    out.rename(ROOT / 'set.json')
if __name__ == '__main__':
    main()
