"""Fit the 85-byte second-person classifier from the frozen training pairs."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(x, y, reg=200):
    mu, sd = x.mean(0), x.std(0).clip(.07)
    a = np.ascontiguousarray(np.c_[(x-mu)/sd, np.ones(len(x))])

    def objective(w):
        z = a@w
        g = a.T@(expit(z)-y)
        g[:-1] += reg*w[:-1]
        return (np.logaddexp(0, z)-y*z).sum()+.5*reg*w[:-1]@w[:-1], g

    sol = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1e-9, 'maxiter': 300})
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x[:-1]/sd
    scale = np.float32(np.abs(w).max()/127)
    q = np.rint(w/scale).astype('i1')
    bias = np.float32(sol.x[-1]-mu@(q.astype(float)*scale))
    return q.tobytes()+np.array([scale, bias], '<f').tobytes()+bytes([20, 55, 90])


if __name__ == '__main__':
    a = np.fromfile('pairs24.f64', '<f8').reshape(-1, 75)
    assert a.shape == (2807, 75) and a[:, 0].sum() == 81 and np.isfinite(a).all()
    blob = fit(a[:, 1:], a[:, 0])
    assert len(blob) == 85
    Path('overlap24.bin').write_bytes(blob)
    print(sha256(blob).hexdigest(), ' overlap24.bin')
