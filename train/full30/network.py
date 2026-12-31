"""Factorized 36-channel spatial filters and nonlinear 1x1 projections."""
from pathlib import Path
import json
import subprocess
import numpy as np
from scipy.special import expit, softmax

# Same signed low 64 bits as kana-power-context and power28.
ASCII = np.arange(32, 127, dtype=np.uint64)
POWERS = np.power(ASCII[:, None], np.arange(11, 21, dtype=np.uint64)).view(np.int64)
TABLE = POWERS.astype('f') * np.float32(2.**-63)

# The mirror of each ten-channel group swaps input halves.
REV = np.arange(16) ^ 8
SIGNS = np.array([1, -1, 1, 1, 1], 'f')


def bases():
    raw = json.loads(subprocess.check_output(['node', Path(__file__).with_name('codec.cjs')]))
    result = []
    for net in raw:
        layers = []
        for i, (w, b) in enumerate(net['layers']):
            k = np.array(w, 'f').reshape(3, 1 if i == 4 else 3, -1, 16)
            if not i:
                k = np.pad(k, ((0, 0), (0, 0), (0, 1), (0, 0)))
            layers.append((k, np.array(b, 'f'), 2 if i >= 3 else 1))
        result.append((layers, np.array(net['head'], 'f').reshape(5, 16).T.copy(),
                       np.array(net['bias'], 'f')))
    return result


def conv(x, layer):
    k, b, step = layer
    n, h, w, _ = x.shape
    h -= 2*step
    w -= k.shape[1]-1
    out = np.zeros((n, h, w, 16), dtype=x.dtype)
    for r in range(3):
        for j in range(k.shape[1]):
            v = x[:, r*step:r*step+h, j:j+w]
            out.reshape(-1, 16)[:] += v.reshape(-1, 16) @ k[r, j]
    out += b
    return out


def backconv(dy, layer):
    k, _, step = layer
    n, h, w, _ = dy.shape
    dx = np.zeros((n, h+2*step, w+k.shape[1]-1, 16), dtype=dy.dtype)
    for r in range(3):
        for j in range(k.shape[1]):
            dx[:, r*step:r*step+h, j:j+w] += (dy.reshape(-1, 16) @ k[r, j].T).reshape(dy.shape)
    return dx


def expand(vectors, scales, biases):
    v = vectors[:160].reshape(5, 2, 16, 10)*.375
    full = np.concatenate((v, v[:, :, REV]), axis=3)
    head = vectors[160:, :8].T * scales[10:]
    return ([(u, v.T.copy(), r, g) for (u, v), (r, g) in zip(full, scales[:10].reshape(5, 2))],
            np.vstack((head, head*SIGNS)), np.array([biases[0], 0, 0, biases[1], 0]))


def materialize(params, temp, discrete):
    logits, logscale, bias = params
    p = softmax(logits/temp, axis=1)
    if not discrete:
        return expand(p @ TABLE, np.exp(logscale), bias), p, None
    ids = logits.argmax(1)
    q = np.rint(160+16*logscale/np.log(2)).clip(0, 128).astype('u1')
    den = np.array([128, 512], 'f')
    b = np.rint(bias*den).clip(-128, 127).astype('i1')
    codes = (ids+32).astype('u1')
    blob = bytes(codes[:160])+bytes(q[:10])+bytes(codes[160:])+bytes(q[10:])+bytes(b)
    assert len(blob) == 182
    return expand(TABLE[ids], np.exp2((q.astype('f')-160)/16), b/den), p, blob


def chain(derivs, p, logscale, net, temp):
    layers, dw, db = derivs
    full = np.stack([np.stack((du, dv.T)) for du, dv, _, _ in layers])
    half = .375*(full[:, :, :, :10]+full[:, :, REV, 10:])
    g = np.zeros((165, 10), dtype=full.dtype)
    g[:160] = half.reshape(160, 10)
    g[160:, :8] = (dw[:8]+dw[8:]*SIGNS).T*np.exp(logscale[10:, None])
    score = g @ TABLE.T
    dl = p*(score-(score*p).sum(axis=1, keepdims=True))/temp
    dlog = np.r_[np.array([a[2:] for a in layers]).ravel()*np.exp(logscale[:10]),
                 (dw*net[1]).sum(0)]
    return [dl, dlog, db[[0, 3]]]


def block(z, adapter):
    u, v, r, gain = adapter
    x = z.reshape(-1, 16)
    h = x @ u
    a = x+r*np.concatenate((h[:, :8], h[:, 10:18]), axis=1)
    sa, sh = expit(a), expit(h)
    extra = h*sh
    b = extra @ v
    sb = expit(b)
    y = a*sa+gain*(b*sb)
    return y.reshape(z.shape), (x, h, a, extra, b, sa, sh, sb)


def gradblock(dy, adapter, tape):
    u, v, r, gain = adapter
    x, h, a, extra, b, sa, sh, sb = tape
    d = dy.reshape(-1, 16)
    da = d*sa*(1+a*(1-sa))
    dg = (d*b*sb).sum()
    db = (gain*d)*sb*(1+b*(1-sb))
    dv = extra.T @ db
    dh = (db @ v.T)*sh*(1+h*(1-sh))
    dr = (da[:, :8]*h[:, :8]).sum()+(da[:, 8:]*h[:, 10:18]).sum()
    dh[:, :8] += r*da[:, :8]
    dh[:, 10:18] += r*da[:, 8:]
    du = x.T @ dh
    return (da+dh @ u.T).reshape(dy.shape), (du, dv, dr, dg)


def forward(first, base, update=None):
    layers, head, bias = base
    x, tape = first, []
    if update is not None:
        blocks, dh, db = update
        head, bias = head+dh, bias+db
    for i, layer in enumerate(layers):
        z = conv(x, layer) if i else x
        if update is None:
            x = z*expit(z)
        else:
            x, t = block(z, blocks[i])
            tape.append(t)
    y = x.reshape(len(x), 16)
    return y @ head+bias, y, tape


def backward(delta, features, tape, base, net):
    layers, head, _ = base
    blocks, dh, _ = net
    dy = (delta @ (head+dh).T)[:, None, None, :]
    gradients = []
    for i in reversed(range(5)):
        dz, grad = gradblock(dy, blocks[i], tape[i])
        gradients.append(grad)
        if i:
            dy = backconv(dz, layers[i])
    return gradients[::-1], features.T @ delta, delta.sum(0)

