from pathlib import Path
import numpy as np
import train as common
from dev import loaddev
import os
def data():
    old=np.concatenate([common.load('train'),common.load('extra')])
    folder=Path(os.environ.get("TEACH","/tmp/teach"))
    add=common.corpus('coco',folder)
    p=common.prior(np.concatenate([old,add]))
    assert p==(common.ROOT/'v2.bin').read_bytes()[:32]
    a,b=common.train_features(old,p,85000)
    c,d=common.train_features(add,p,85000)
    return np.vstack([a,c]),np.r_[b,d]
if __name__=='__main__':
    x,y=data()
    np.savez(common.ROOT/'sample.npz',x=x,y=y)
    print('saved',x.shape,y.shape)
