"""Fit the v12 second-pass logistic classifier on dev11 proposals."""
import argparse
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(x,y):
    mu=x.mean(0)
    sd=x.std(0).clip(.12)
    # The symmetric patch has many more dimensions than the geometry.
    # Give individual histogram bins stronger regularization.
    sd[52:]/=.15
    a=np.c_[np.ones(len(x)),(x-mu)/sd]
    def objective(b):
        z=a@b
        penalty=b*30
        penalty[0]=0
        loss=(np.logaddexp(0,z)-y*z).sum()+.5*b@penalty
        return loss,a.T@(expit(z)-y)+penalty
    m=minimize(objective,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,
               options={'ftol':1e-11,'maxiter':400})
    if not m.success:
        raise ValueError(m.message)
    weights=m.x[1:]/sd
    # Feature 51 indicates an already accepted training box. Inference only
    # needs the coefficients for additional boxes (bit 51 always zero).
    coef=np.delete(weights,51)
    bias=m.x[0]-mu@weights
    lengths=[51,448,112]
    scale=[]
    chunks=[]
    for part in np.split(coef,np.cumsum(lengths)[:-1]):
        s=np.float32(max(abs(part))/127)
        scale.append(s)
        q=np.rint(part/s).astype('i1')
        chunks.append(q.tobytes())
    quant=np.concatenate([np.frombuffer(chunk,'i1')*np.float64(s) for chunk,s in zip(chunks,scale)])
    # Offset quantization error at the mean of the training features.
    bias+=np.delete(mu,51)@(coef-quant)
    return b''.join(chunks)+np.array([*scale,bias],'<f4').tobytes()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    rows=json.loads(args.data.read_text())
    examples=[b for r in rows for b in r['data'] if b['y']>=0]
    examples.extend(b for r in rows for b in r['strong'])
    x=np.array([b['f'] for b in examples])
    y=np.array([b['y'] for b in examples])
    if len(rows)!=601 or x.shape!=(5052,612) or y.sum()!=1283 or not np.isfinite(x).all():
        raise ValueError('Expected finite dev11 features from 601 active images')
    args.dest.write_bytes(fit(x,y))
    print(x.shape,int(y.sum()),'positive',args.dest.stat().st_size,'bytes')


if __name__=='__main__':
    main()
