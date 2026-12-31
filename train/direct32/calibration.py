"""Calibrate a 23-byte int4 classifier on original and new grid boxes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'rerank31'))
import calibrate as rank

DIM = rank.DIM = 36


def quantize(a, mu, std, theta, y, weights, d):
    # Coordinate descent in a quadratic approximation of the calibrated
    # loss. Centering removes the intercept from the rounding problem.
    w = theta[:-1]/std
    z = a@theta[:-1]+theta[-1]
    prob = expit(z)
    curvature = weights*prob*(1-prob)
    c = np.average(a, weights=curvature, axis=0)
    h = ((a-c).T*curvature)@(a-c)+6*np.eye(DIM)
    if len(d):
        q = expit(d@theta[:-1])
        h += .10*(d.T*(q*(1-q)))@d
    h = h*std[:,None]*std[None,:]
    scales = np.ceil(128+12*np.log2(np.maximum(1.e-8,np.max(np.abs(w.reshape(3,12)),axis=1)/7))).clip(0,255)
    scale = np.exp2((np.repeat(scales,12)-128)/12)
    codes = np.rint(w/scale).clip(-8,7)
    for _ in range(12):
        old = codes.copy()
        for i in range(DIM):
            v = codes*scale
            opt = v[i] - h[i]@(v-w)/h[i,i]
            codes[i] = np.rint(opt/scale[i]).clip(-8,7)
        if np.array_equal(old,codes):
            break
    v = codes*scale
    bias = theta[-1] - v@mu
    scores = a@(v*std)+v@mu
    for _ in range(10):
        p = expit(scores+bias)
        bias -= (weights@(p-y))/(weights@(p*(1-p)))
    packed = codes.astype(int)&15
    values = (packed[::2]+16*packed[1::2]).astype('u1').tobytes()
    return values+scales.astype('u1').tobytes()+struct.pack('<h',round(256*bias))


def train(rows, folder, key, view):
    name = f'{key}-{view}'
    hash_ = hashlib.sha256((folder/key/'body.bin').read_bytes()).hexdigest()
    source_view=view if view<2 else 0
    with (folder/f'{key}-{source_view}.dat').open('rb') as f:
        batches = list(rank.read_data(rows,f,hash_,source_view))
    x, y, wt, ids, source = [np.concatenate(b).astype(float) for b in zip(*batches)]
    if view==2:
        # A specialist trained solely on proposals of the direct convolutions.
        keep = source==3
        x,y,wt,ids,source=[v[keep] for v in (x,y,wt,ids,source)]
    assert x.shape==(len(y),DIM) and np.isfinite(x).all()
    mu, std = x.mean(0), x.std(0).clip(min=.05)
    a = np.ascontiguousarray((x-mu)/std)
    d = np.empty((0,DIM))
    first = rank.fit(a,y,wt,d)
    out = dict(body=hash_, key=key, view=view, samples=len(y), positives=int(y.sum()),
               bySource=[int(y[source==j].sum()) for j in range(4)], rankers={})
    for method in ('logistic','pair'):
        if method=='pair':
            d = rank.pairs(a,y,ids,a@first[:-1])
        theta = rank.fit(a,y,wt,d) if len(d) else first
        blob = quantize(a,mu,std,theta,y,wt,d)
        assert len(blob)==23
        (folder/f'{name}-{method}.bin').write_bytes(blob)
        out['rankers'][method] = dict(pairs=len(d),sha256=hashlib.sha256(blob).hexdigest())
    print(json.dumps(out))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cal',type=Path)
    ap.add_argument('folder',type=Path)
    ap.add_argument('key')
    ap.add_argument('view',type=int)
    args=ap.parse_args()
    rows=json.loads(args.cal.read_text())
    assert len(rows)==1366 and sum(len(r['gt']) for r in rows)==4874
    train(rows,args.folder,args.key,args.view)
