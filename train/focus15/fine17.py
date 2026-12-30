"""Regular-grid classifier for the four finest levels. Fit only on dev11."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(x, y):
    mu = x.mean(0)
    sd = x.std(0).clip(.06)
    a = np.c_[(x-mu)/sd, np.ones(len(x))]
    penalty = 100

    def objective(w):
        logits = a@w
        grad = a.T@(expit(logits)-y)
        grad[:-1] += penalty*w[:-1]
        loss = np.logaddexp(0, logits).sum() - logits@y + .5*penalty*(w[:-1]@w[:-1])
        return loss, grad

    sol = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 300, 'ftol': 1e-10})
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x[:-1]/sd
    bias = sol.x[-1]-mu@w
    scale = np.float32(abs(w).max()/127)
    # As in the two v15 rankers, the indicator for an already matched
    # region is training-only. It is always zero for an eligible peak.
    codes = np.rint(w[:-1]/scale).astype('i1')
    return codes.tobytes() + np.array([scale, bias], '<f').tobytes()


def fine(refs, cfg, output):
    rows = json.loads(Path('fine17.json').read_text())
    assert [r['id'] for r in rows] == [r['id'] for r in refs]
    assert cfg[27] == 4
    peaks = np.array([p for r in rows for p in r['peaks']])
    desc = np.fromfile('fine17.f64', '<d').reshape(-1, 153).astype(float)
    assert len(desc) == len(peaks) and np.isfinite(desc).all()
    ids = np.repeat(np.arange(len(rows)), [len(r['peaks']) for r in rows])
    active = peaks[:, 7] < cfg[2]/100
    labels = np.where(active, peaks[:, 6], peaks[:, 5])
    head = np.clip(peaks[:, 8]-cfg[6]/100, 0, cfg[7])
    x = np.c_[desc[:, :45], head, ~active]
    scores = np.zeros(len(peaks))
    for fold in range(6):
        test = ids % 5 == fold
        train = ~test & (labels != -2)
        blob = fit(x[train], (labels[train] >= 0).astype(float))
        scale, bias = np.frombuffer(blob, '<f', count=2, offset=46)
        codes = np.frombuffer(blob, 'i1', count=46)
        scores[test] = x[test, :46]@codes*scale + bias
    if output:
        output.write_bytes(blob)
    scores += (cfg[28]+cfg[29]*x[:, 17])/100
    result = [[] for _ in rows]
    for i in np.flatnonzero(active & (scores >= 0)):
        j = ids[i]
        if len(rows[j]['boxes']) >= cfg[26]:
            result[j].append([*peaks[i, :4], .7+scores[i]])
    return result
