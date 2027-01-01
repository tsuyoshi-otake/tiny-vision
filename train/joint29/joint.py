"""Joint training of the shared B5 filters, original B readout and auxiliary head."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
from scipy.special import expit, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "power28"))
from train_power import TABLE, SCALE, quant

VECTORS = TABLE[:, :8]
FLIP = np.array([1, -1, 1, 1, 1], "f")
MIRROR = np.arange(48) ^ 8
REG = np.array([1, 1, .65, .85], "f")
WIDTH_SHIFT = np.float32(2.25 * np.log(.5/.37))


def initial():
    code = Path(__file__).with_name("codec.cjs")
    return [np.asarray(a, "f") for a in json.loads(subprocess.check_output(["node", code]))]


def start(base, rng):
    _, _, v, c = base
    side_bias = c.copy()
    side_bias[3] -= WIDTH_SHIFT
    return [rng.normal(0, .15, (48, 95)).astype("f"), np.full(8, -3.9, "f"),
            np.zeros(8, "f"), np.zeros_like(v), np.zeros_like(c), v.copy(), side_bias]


def readout(v, c, factor):
    head, scale, q = quant(v*factor, 4)
    u = np.rint(c*factor*SCALE).clip(-128, 127).astype("i1")
    u[1] = 0
    nib = q.T.ravel().astype("u1") & 15
    blob = bytes(nib[::2] | (nib[1::2] << 4)) + bytes(scale) + bytes(u)
    return head/factor, u/SCALE/factor, blob


def combine(base, params, temp, discrete):
    w, b, v, c = base
    logits, loggain, db, dv, dc, a, d = params
    p = softmax(logits/temp, axis=1)
    if not discrete:
        dw = (p @ VECTORS)*np.exp(loggain)
        return [w+dw, b+db, v+dv, c+dc, a, d], p, None
    ids = logits.argmax(1)
    scales = np.rint(128+16*loggain/np.log(2)).clip(0, 255).astype("u1")
    dw = VECTORS[ids]*np.exp2((scales.astype("f")-128)/16)
    bias = np.rint(db*512).clip(-128, 127).astype("i1")
    dv, dc, main = readout(dv, dc, 8)
    a, d, side = readout(a, d, 1)
    body = bytes((ids+32).astype("u1"))+bytes(scales)+bytes(bias)+main+side
    assert len(body) == 124
    return [w+dw, b+bias.astype("f")/512, v+dv, c+dc, a, d], p, body


def project(y, v, c):
    return y[:, :8] @ v + (y[:, 8:] @ v)*FLIP + c


def supervised(z, g, wide, shift):
    target = g[:, 0]
    pos = 1+.65*g[:, 5]+wide*(g[:, 6] > .58)+.75*(g[:, 7] < 75)
    wt = 1+(pos-1)*target
    truth = g[:, 1:5].copy()
    truth[:, 2] += shift
    error = z[:, 1:]-np.clip(truth, -2.5, 2.5)
    rho = np.sqrt(.16+error*error)
    reg = (.8*pos*target)[:, None]*REG
    cost = np.sum(wt*(np.logaddexp(0, z[:, 0])-target*z[:, 0]))+np.sum(reg*(rho-.4))
    delta = np.column_stack((wt*(expit(z[:, 0])-target), reg*error/rho))
    return cost, delta


def head_grad(y, v, delta):
    dw = y[:, :8].T @ delta+y[:, 8:].T @ (delta*FLIP)
    db = delta.sum(0)
    db[1] = 0
    dy = np.column_stack((delta @ v.T, (delta*FLIP) @ v.T))
    return dw, db, dy


def objective(batch, base, actual, strength, aux_weight=1.):
    w, b, v, c, a, d = actual
    x, old, labels = batch[:, :48], batch[:, 48:64], batch[:, 64:]
    f = x @ np.hstack((w, w[MIRROR]))+np.tile(b, 2)
    s = expit(f)
    y = f*s
    teacher = project(old, *base[2:])
    main = project(y, v, c)
    aux = project(y, a, d)
    main_loss, primary = supervised(main, labels, 0., WIDTH_SHIFT)
    side_loss, extra = supervised(aux, labels, 3., 0.)
    # The old detection head and downstream verifier use both the original
    # logits/geometry and the shared features. Penalize drift in both.
    diff = main-teacher
    features = y-old
    match = np.sum(diff**2)+.1*np.sum(features**2)
    n = len(batch)
    cost = (.2*main_loss+aux_weight*side_loss+.5*strength*match)/n
    gv, gc, left = head_grad(y, v, (.2*primary+strength*diff)/n)
    ga, gd, right = head_grad(y, a, aux_weight*extra/n)
    df = (left+right+(.1*strength/n)*features)*(s+y*(1-s))
    raw = x.T @ df
    gw = raw[:, :8]+raw[MIRROR, 8:]
    gb = df[:, :8].sum(0)+df[:, 8:].sum(0)
    return cost, [gw, gb, gv, gc, ga, gd]


def gradients(g, dw, p, loggain, temp):
    dp = (g[0]*np.exp(loggain)) @ VECTORS.T
    logits = p*(dp-(dp*p).sum(1, keepdims=True))/temp
    return [logits, (g[0]*dw).sum(0), *g[1:]]


def fit(data, base, strength, epochs=12):
    rng = np.random.default_rng(2901)
    params = start(base, rng)
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    rates = [.044, .007, .0025, .0012, .0018, .004, .009]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(data))
        temp = max(.35, 1.-.115*epoch)
        total = 0.
        for i in range(0, len(order), 4096):
            batch = data[order[i:i+4096]]
            actual, p, _ = combine(base, params, temp, epoch >= epochs//3)
            cost, g = objective(batch, base, actual, strength)
            grads = gradients(g, actual[0]-base[0], p, params[1], temp)
            total += float(cost)*len(batch)
            step += 1
            for j, (x, grad) in enumerate(zip(params, grads)):
                if j == 0 and epoch >= epochs*2//3:
                    continue
                m[j] = .9*m[j]+.1*grad
                v[j] = .999*v[j]+.001*grad*grad
                rate = rates[j]*(.08+.92*(1-epoch/epochs))
                x -= rate*((m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-7)+.001*x)
            np.clip(params[1], -5.5, -1.5, out=params[1])
            np.clip(params[2], -.249, .248, out=params[2])
        print(epoch+1, round(total/len(data), 7), flush=True)
    actual, _, blob = combine(base, params, .35, True)
    print("RMS updates", [float(np.mean((x-y)**2)**.5) for x,y in zip(actual, base)])
    return blob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("strength", type=float)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = np.fromfile(args.samples, "<f4").reshape(-1, 72)
    assert len(data) == 1002891
    args.output.write_bytes(fit(data, initial(), args.strength))
