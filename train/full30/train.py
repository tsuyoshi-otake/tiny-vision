"""Fine-tune all spatial stages and all three readouts using shared ASCII seeds."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
from scipy.special import expit
from network import bases, forward, backward, materialize, chain


def objective(z, labels, teacher, strength):
    positive = labels[:, 0] > 0
    focus = 1.+1.0*(labels[:, 5] > .60)+.5*(positive & (labels[:, 6] < 75))
    wt = np.where(positive, focus, .35+2.0*labels[:, 7]).astype(z.dtype)
    # Targets for the sampled center cells, not calibrated detection probabilities.
    logits = (z[:, 0]+1.1)*2
    y = labels[:, 0]
    loc = (z[:, 1:]-np.clip(labels[:, 1:5], -2.4, 2.4))
    rho = np.sqrt(loc*loc+.16)
    reg = (y*wt)[:, None]*np.array([.7, .7, .8, .8], 'f')
    diff = z-teacher
    cost = (wt*(np.logaddexp(logits, 0)-y*logits)).sum()+(reg*(rho-.4)).sum()
    cost += .5*strength*(diff**2).sum()
    grad = np.column_stack((2*wt*(expit(logits)-y), reg*loc/rho))
    return cost/len(z), (grad+strength*diff)/len(z)


def fit(folder, out, strength, seed=3001, epochs=7):
    rng = np.random.default_rng(seed)
    models = bases()
    x = np.load(folder/'z.npy', mmap_mode='r')
    t = np.load(folder/'teacher.npy')
    labels = np.load(folder/'labels.npy')
    assert len(x) == len(labels) == t.shape[1] == 68633
    params = [rng.normal(0, .23, (165, 95)).astype('f'),
              np.log(np.array([.008, .02]*5+[.014, .009, .009, .012, .01], 'f')),
              np.zeros(2, 'f')]
    m = [np.zeros_like(v) for v in params]
    v = [a.copy() for a in m]
    counts = np.zeros(3, int)
    step = 0
    out.mkdir()
    for epoch in range(epochs):
        start = time.time()
        order = rng.permutation(len(x))
        temp = max(.32, 1.0-.17*epoch)
        total = 0.
        # Alternate body, A and B so the same parameters receive all gradients.
        for i in range(0, len(x), 192):
            rows = order[i:i+192]
            j = step % 3
            counts[j] += len(rows)
            update, p, _ = materialize(params, temp, epoch >= 2)
            z, features, tape = forward(x[rows], models[j], update)
            cost, delta = objective(z, labels[rows], t[j, rows], strength)
            total += float(cost)*len(rows)
            grads = chain(backward(delta, features, tape, models[j], update),
                          p, params[1], update, temp)
            del tape
            step += 1
            for k, (a, grad, lr) in enumerate(zip(params, grads, [.045, .009, .0015])):
                if k == 0 and epoch >= epochs-2:
                    continue
                m[k] = .9*m[k]+.1*grad
                v[k] = .999*v[k]+.001*grad*grad
                rate = lr*(1-.85*epoch/epochs)
                a -= rate*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
            np.clip(params[1], -6.9, -1.5, out=params[1])
            np.clip(params[2], [-.99,-.245], [.99,.245], out=params[2])
        assert all(np.isfinite(a).all() for a in params)
        _, _, body = materialize(params, .32, True)
        (out/f'epoch-{epoch+1}.bin').write_bytes(body)
        print(epoch+1, round(total/len(x), 6), round(time.time()-start, 2),
              hashlib.sha256(body).hexdigest(), counts.tolist(), flush=True)
    (out/'body.bin').write_bytes(body)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('strength', type=float)
    args = ap.parse_args()
    fit(args.cache, args.out, args.strength)
