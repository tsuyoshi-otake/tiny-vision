"""Dev follow-up. Only expanded primary, A and B boxes are training examples.
Freeze the CNN, feature schema, view and loss from the selected joint ranker.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from calibrate import read_data, fit, pairs, quantize, DIM


def main(manifest, cache):
    dev = json.loads((Path(__file__).parent/'results/dev.json').read_text())
    key, view = dev['selected']['key'], dev['selected']['view']
    rows = json.loads(manifest.read_text())
    assert len(rows)==1366 and sum(len(r['gt']) for r in rows)==4874
    with (cache/f'{key}-{view}.dat').open('rb') as f:
        batches = list(read_data(rows, f, dev['training']['body'], view))
    x, y, wt, ids, src = [np.concatenate(b).astype(float) for b in zip(*batches)]
    keep = src < 3
    x, y, wt, ids = x[keep], y[keep], wt[keep], ids[keep]
    assert int(y.sum()) == sum(dev['training']['bySource'][:3])
    mu, std = x.mean(0), x.std(0).clip(min=.05)
    a = np.ascontiguousarray((x-mu)/std)
    first = fit(a,y,wt,np.empty((0,DIM)))
    d = pairs(a,y,ids,a@first[:-1])
    theta = fit(a,y,wt,d)
    blob = quantize(a,mu,std,theta,y,wt,d)
    assert len(blob)==32
    (cache/'expanded.bin').write_bytes(blob)
    print(json.dumps(dict(samples=len(y), positives=int(y.sum()), pairs=len(d),
                          sha256=hashlib.sha256(blob).hexdigest())))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
