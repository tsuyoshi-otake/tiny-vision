"""Fit 48 printable seeds for ten B5 filters. The mirror uses the same seeds."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tail27"))
from train import loss, quant

# Same signed-low-64 rule as kana-power-context/src/power.py.
ASCII = np.arange(32, 127, dtype=np.uint64)
POWERS = np.power(ASCII[:, None], np.arange(11, 21, dtype=np.uint64)).view(np.int64)
TABLE = POWERS.astype("f") * np.float32(2.**-63)
SCALE = np.array([16, 48, 48, 48, 48], "f")


def start(rng):
    obj = json.loads(subprocess.check_output(["node", str(Path(__file__).resolve().parents[1] / "tail27/init.cjs")]))
    bias = np.array(obj["bias"], "f")
    bias[3] += 2.25*np.log(.37/.50)
    v = np.vstack([np.asarray(obj["head"], "f"), rng.normal(0, .035, (10, 5)).astype("f")])
    logits = rng.normal(0, .15, (48, len(TABLE))).astype("f")
    return [logits, np.full(10, -1.45, "f"), np.zeros(10, "f"), v, bias]


def materialize(params, temp, discrete):
    logits, loggain, b, v, c = params
    p = softmax(logits/temp, axis=1)
    ids = logits.argmax(1)
    gain = np.exp(loggain)
    if not discrete:
        return [(p @ TABLE)*gain, b, v, c], p, None
    gain_codes = np.rint(128+16*np.log2(gain)).clip(0, 255).astype("u1")
    a = np.rint(b*64).clip(-128, 127).astype("i1")
    h, scale, code = quant(v, 4)
    u = np.rint(c*SCALE).clip(-128, 127).astype("i1")
    u[1] = 0
    nib = code.T.ravel().astype("u1") & 15
    blob = bytes((ids+32).astype("u1")) + bytes(gain_codes) + bytes(a)
    blob += bytes(nib[::2] | (nib[1::2] << 4)) + bytes(scale) + bytes(u)
    assert len(blob) == 123
    w = TABLE[ids]*np.exp2((gain_codes.astype("f")-128)/16)
    return [w, a.astype("f")/64, h, u/SCALE], p, blob


def backward(grad, w, p, loggain, temp):
    dw, db, dv, dc = grad
    dp = (dw*np.exp(loggain)) @ TABLE.T
    dlogits = p*(dp-(dp*p).sum(1, keepdims=True))/temp
    return [dlogits, (dw*w).sum(0), db, dv, dc]


def fit(data, wide, epochs):
    rng = np.random.default_rng(2801)
    params = start(rng)
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    rates = [.045, .006, .009, .004, .009]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(data))
        temp = max(.3, 1.-.11*epoch)
        total = 0.
        # Annealed mixtures first, then hard seeds in the forward pass.
        # Use the softmax derivative until freezing seeds for final tuning.
        for i in range(0, len(order), 4096):
            batch = data[order[i:i+4096]]
            actual, p, _ = materialize(params, temp, epoch >= epochs//3)
            value, grad = loss(batch, actual, wide)
            grads = backward(grad, actual[0], p, params[1], temp)
            total += float(value)*len(batch)
            step += 1
            for j, (x, g) in enumerate(zip(params, grads)):
                if j == 0 and epoch >= epochs*2//3:
                    continue
                m[j] = .9*m[j] + .1*g
                v[j] = .999*v[j] + .001*g*g
                lr = rates[j]*(.1+.9*(1-epoch/epochs))
                x -= lr*((m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-7)+.001*x)
            np.clip(params[1], -5., 1., out=params[1])
            np.clip(params[2], -1.95, 1.95, out=params[2])
        print(epoch+1, round(total/len(data), 7), flush=True)
    return materialize(params, .3, True)[2]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--wide", type=float, required=True)
    args = cli.parse_args()
    inputs = np.fromfile(args.samples, dtype="<f4").reshape(-1, 72)
    assert len(inputs) == 1002891
    model = fit(inputs, args.wide, 16)
    args.output.write_bytes(model)
    print(hashlib.sha256(model).hexdigest(), model[:48])
