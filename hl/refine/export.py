"""Fold BatchNorm and transpose convolutions to native NHWC. Verify exported weights."""
import sys,ctypes as ct
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as fn
work,out=map(Path,sys.argv[1:3])
torch.set_num_threads(1)
net=torch.load(work/'best.pt',map_location='cpu',weights_only=True)
weights=[]
raw=np.memmap(work/'train.f16',mode='r',dtype=np.float16).reshape(-1,16,10,16)
d=np.load(work/'data.npz');idx=np.where(d['info'][:,3]==1)[0]
patches=raw[idx].astype('f')
x=torch.from_numpy(patches).permute(0,3,1,2)
for j,s in enumerate([1,2,1,2,1]):
    i=3*j
    w=net[str(i)+'.weight']
    g=lambda k:net[f'{i+1}.{k}']
    gain=g('weight')/(g('running_var')+1e-5).sqrt()
    bias=g('bias')-g('running_mean')*gain
    z=w*gain[:,None,None,None]
    x=fn.relu(fn.batch_norm(fn.conv2d(x,w,stride=s,padding=1),g('running_mean'),g('running_var'),g('weight'),g('bias')))
    weights.extend([bias.numpy(),z.permute(2,3,1,0).numpy()])
w=net['17.weight'];b=net['17.bias']
target=fn.linear(x.flatten(1),w,b).numpy()
weights.extend([w.reshape(6,48,4,3).permute(0,2,3,1).numpy(),b.numpy()])
packed=np.concatenate([t.reshape(-1) for t in weights]).astype('<f2')
assert np.isfinite(packed).all() and len(packed)==53750,len(packed)
packed.tofile(out/'cnn.f16')
c=ct.CDLL(str((work/'check.so').resolve()))
c.init(ct.c_void_p(packed.ctypes.data))
c.forward.argtypes=[ct.c_void_p,ct.c_void_p]
c.forward.restype=None
pred=np.zeros_like(target)
for p,q in zip(patches,pred):
    c.forward(p.ctypes.data,q.ctypes.data)
diff=np.abs(target-pred)
print('PyTorch FP32 vs C FP16 weights, dev patches',len(pred),'max',diff.max(),'mean',diff.mean())
assert diff.max()<.06
np.save(work/'dev.npy',pred)
