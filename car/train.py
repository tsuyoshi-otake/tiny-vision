"""Fit the side-view car model using only TrainImages."""
from pathlib import Path
import subprocess, sys, os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from sklearn.svm import LinearSVC
base=Path(__file__).resolve().parent
raw=subprocess.check_output(['node',str(base/'data.cjs'),sys.argv[1],'train'])
x=np.frombuffer(raw,dtype='<f4').reshape(-1,384).astype(float)
y=np.repeat(np.arange(1050)<550,10)
book=(np.arange(256,dtype=np.int64)[:,None]**np.array([14,15],np.int64))>>57
def fit(x,y):
    model=LinearSVC(C=.07,dual=False,class_weight={False:2.,True:1.},random_state=15).fit(x,y)
    w=model.coef_.ravel()
    # Candidate scales and nearest int64-overflow weight pairs.
    best=None
    for scale in np.linspace(.53,1.15,36)*np.abs(w).max()/63:
        seeds=((book[None,:,:]*scale-w.reshape(-1,1,2))**2).sum(-1).argmin(1)
        q=book[seeds].ravel()
        loss=np.linalg.norm((scale*q-w))
        if best is None or loss<best[0]:best=(loss,seeds,q,scale)
    _,seeds,q,scale=best
    offset=np.mean(x@(scale*q-w))-model.intercept_[0]
    print('correlation',np.corrcoef(w,q)[0,1], 'offset',offset, 'scale',scale)
    return q,scale,offset,seeds
split=np.repeat(np.arange(1050)%5==0,10)
q,s,b,_=fit(x[~split],y[~split])
print('First-pass validation margins before mining (augmented positive and negative)')
for c in [True,False]:
    p=x[split&(y==c)]@q*s-b
    print(len(p),np.percentile(p,[0,2,5,10,25,50,75,90,95,98,99,99.9,100]))
q,s,b,seeds=fit(x,y)
hard=np.frombuffer(subprocess.check_output(['node',str(base/'data.cjs'),sys.argv[1],'mine'],input=q.astype('<f8').tobytes()),dtype='<f4').reshape(-1,384)
q,s,b,seeds=fit(np.vstack((x,hard)),np.r_[y,np.zeros(len(hard),bool)])
threshold=1.4
(base/'car.bin').write_bytes(seeds.astype('u1').tobytes()+np.array([(b+threshold)/s,s],dtype='<f4').tobytes())
