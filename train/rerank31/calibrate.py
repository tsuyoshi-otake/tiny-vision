"""Train on missed people, using raw and within-photo ranking losses."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tail27'))
from rank import hits, ious

DIM = 54


def read_data(rows, file, digest, view):
    for index, r in enumerate(rows):
        m = json.loads(file.readline())
        assert (m['id'], m['hash'], m['view']) == (r['id'], digest, view)
        boxes = np.array(m['boxes'], float)
        if not len(boxes):
            continue
        x = np.frombuffer(file.read(4*DIM*len(boxes)), '<f4').reshape(-1, DIM)
        base = [dict(zip(['x','y','w','h','score'], b)) for b in m['base']]
        assigned = hits(r, sorted(base, key=lambda b:-b['score']))
        def rect(g):
            return [g[k] for k in 'xywh']
        missing = [rect(g) for i,g in enumerate(r['gt']) if i not in assigned]
        u = ious(boxes[:,:4], missing)
        ignore = ious(boxes[:,:4], [rect(g) for g in r['ignore']]).max(1, initial=0)
        y = u.max(1, initial=0) >= .5
        keep = y | (ignore < .5)
        # A cluster of five near-duplicates is still only one person.
        w = np.ones(len(y))
        if y.any():
            which = u[y].argmax(1)
            w[y] = np.bincount(which)[which]**-.5
        if r['gt'] and not any(g['standing'] for g in r['gt']):
            w *= .4
        yield x[keep], y[keep], w[keep], np.full(keep.sum(),index), boxes[keep,5]
    assert not file.read()


def pairs(x, y, ids, guess):
    # Mine up to four false alarms from the same photo for each positive.
    p, n = [], []
    for start,end in zip(np.r_[0,np.flatnonzero(np.diff(ids))+1],
                         np.r_[np.flatnonzero(np.diff(ids))+1,len(ids)]):
        neg = start+np.flatnonzero(y[start:end]==0)
        high = neg[np.argsort(-guess[neg], kind='stable')[:4]]
        for i in start+np.flatnonzero(y[start:end]):
            p.extend([i]*len(high))
            n.extend(high)
    return x[p]-x[n]


def fit(a, y, weights, d, reg=6.):
    def loss(theta):
        z = a@theta[:-1]+theta[-1]
        cost = weights@(np.logaddexp(0,z)-z*y)+.5*reg*(theta[:-1]@theta[:-1])
        t = weights*(expit(z)-y)
        g = a.T@t+reg*theta[:-1]
        if len(d):
            gap = d@theta[:-1]
            cost += .10*np.logaddexp(0,-gap).sum()
            g -= .10*(d.T@expit(-gap))
        return cost, np.r_[g,t.sum()]
    r = minimize(loss, np.r_[np.zeros(DIM),-4.], jac=True, method='L-BFGS-B',
                 options={'ftol':1e-10, 'maxiter':450})
    if not r.success:
        raise ValueError(r.message)
    return r.x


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
    scales = np.ceil(128+12*np.log2(np.maximum(1.e-8,np.max(np.abs(w.reshape(3,18)),axis=1)/7))).clip(0,255)
    scale = np.exp2((np.repeat(scales,18)-128)/12)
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
    hash_ = hashlib.sha256((folder/f'{key}.bin').read_bytes()).hexdigest()
    with (folder/f'{name}.dat').open('rb') as f:
        batches = list(read_data(rows,f,hash_,view))
    x, y, wt, ids, source = [np.concatenate(b).astype(float) for b in zip(*batches)]
    assert x.shape==(len(y),DIM) and np.isfinite(x).all()
    mu, std = x.mean(0), x.std(0).clip(min=.05)
    a = np.ascontiguousarray((x-mu)/std)
    d = np.empty((0,DIM))
    first = fit(a,y,wt,d)
    out = dict(body=hash_, key=key, view=view, samples=len(y), positives=int(y.sum()),
               bySource=[int(y[source==j].sum()) for j in range(6)], rankers={})
    for method in ('logistic','pair'):
        if method=='pair':
            d = pairs(a,y,ids,a@first[:-1])
        theta = fit(a,y,wt,d) if len(d) else first
        blob = quantize(a,mu,std,theta,y,wt,d)
        assert len(blob)==32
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
