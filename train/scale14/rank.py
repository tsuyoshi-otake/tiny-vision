"""Fit a 713-coefficient secondary classifier. The final code uses no libraries."""
from pathlib import Path
from sys import argv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def fit(x, y, overlap):
    # Include a separate intercept adjustment for the training examples
    # derived from proposals that match an existing detection.
    z = np.column_stack([x, overlap])
    mu = z.mean(0)
    sd = z.std(0).clip(.07)
    sd[:45] *= .60
    sd[153:713] /= .10
    sd[-1] = .10
    z = np.ascontiguousarray(np.c_[(z-mu)/sd, np.ones(len(z))])
    y = y.astype(float)

    def objective(w):
        logits = z @ w
        value = np.logaddexp(0, logits).sum() - y @ logits
        grad = z.T @ (expit(logits)-y)
        grad[:-1] += 100*w[:-1]
        return value+50*(w[:-1] @ w[:-1]), grad

    opt = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter':400, 'ftol':1e-9})
    assert opt.success, opt.message
    w = opt.x[:-1]/sd
    return w[:-1], opt.x[-1]-w@mu

def pack(w, b):
    scales, coefs = [], []
    for block in np.split(w, [45, 153, 601]):
        scale = np.float32(max(abs(block).max()/127, 1e-9))
        scales.append(scale)
        coefs.append(np.rint(block/scale).astype('i1'))
    return np.concatenate(coefs).tobytes()+np.array([*scales, b], '<f').tobytes()

def main():
    data = np.fromfile(argv[1], '<f').reshape(-1, 716).astype('d')
    rows = data[data[:,2] != -2]
    assert len(np.unique(data[:,0])) == 617 and np.isfinite(data).all()
    print('total, used, positive',len(data),len(rows),sum(rows[:,2]>=0))
    w, b = fit(rows[:,3:], rows[:,2] >= 0, rows[:,1])
    Path(argv[2]).write_bytes(pack(w, b))

if __name__ == '__main__':
    main()
