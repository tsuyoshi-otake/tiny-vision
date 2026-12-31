"""Measure the spatial changes and the end-to-end drift for trained models.
This diagnostic only uses training samples, never the evaluation labels.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from network import bases, conv, forward, expand, TABLE, block, expit


def decode(path):
    b = np.frombuffer(path.read_bytes(), 'u1')
    assert b.size == 182
    ids = np.r_[b[:160], b[170:175]]
    scales = np.exp2((np.r_[b[160:170], b[175:180]].astype('f')-160)/16)
    bias = b[180:182].view('i1')/np.array([128, 512], 'f')
    return expand(TABLE[ids-32], scales, bias)


def rms(a):
    return float(np.sqrt(np.mean(a.astype('d')**2)))


def measure(model, net, first):
    layers, _, _ = model
    blocks, _, _ = net
    x, old = first, first
    levels = []
    for i, (layer, adapter) in enumerate(zip(layers, blocks, strict=True)):
        u, v, r, gain = adapter
        # Fold the generated mixing into the spatial kernels for counting.
        w = layer[0].reshape(-1, 16)
        extra = w @ u
        delta = r*np.column_stack((extra[:, :8], extra[:, 10:18]))
        if i:
            x = conv(x, layer)
            old = conv(old, layer)
        old = old*expit(old)
        x = block(x, adapter)[0]
        levels.append(dict(generatedNonzero=int(np.count_nonzero(u)+np.count_nonzero(v)),
            changed=int(np.any(delta != 0, axis=0).sum()),
            added=int(np.any(extra != 0, axis=0).sum()),
            relativeSpatialRMS=rms(delta)/rms(w), relativeFeatureRMS=rms(x-old)/rms(old),
            r=float(r), gain=float(gain)))
    z = forward(first, model, net)[0]
    teacher = forward(first, model)[0]
    return dict(levels=levels, scoreRMS=rms(z[:, 0]-teacher[:, 0]),
                regressionRMS=rms(z[:, 1:]-teacher[:, 1:]))


def main(root):
    nets = bases()
    s = np.load(root/'teacher/z.npy', mmap_mode='r')
    first = s[np.linspace(0, len(s)-1, 512, dtype=int)]
    out = {}
    for i in ('2', '16', '64'):
        path = root/('fit-'+i)/'body.bin'
        net = decode(path)
        out[i] = dict(hash=hashlib.sha256(path.read_bytes()).hexdigest(),
            patches=len(first), streams=[measure(m, net, first) for m in nets])
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
