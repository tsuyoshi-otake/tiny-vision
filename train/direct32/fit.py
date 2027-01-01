"""Train printable seeds with a straight-through gradient on the actual filters."""
from pathlib import Path
import sys
import hashlib
import json
import time
import numpy as np
from direct import forward, backward, objective, materialize

CASES={'balanced':(.5,1.), 'wide':(.10,4.), 'stable':(5.,1.)}


def start(seed=3201):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,.16,(159,95)).astype('f'),np.log(np.array([.125,.16,.16,.16,.26],'f')),
            np.zeros(12,'f'),rng.normal(0,.06,(4,5)).astype('f'),np.zeros(2,'f')]


def fit(folder,out,key,epochs=8):
    strength,wide=CASES[key]
    xs=[np.load(folder/f'{i}.npy', mmap_mode='r') for i in range(6)]
    y=np.load(folder/'labels.npy')
    assert len(y)==68633 and all(len(x)==len(y) for x in xs)
    rng=np.random.default_rng(3202)
    params=start()
    m=[np.zeros_like(a) for a in params]
    v=[np.zeros_like(a) for a in params]
    rates=[.036,.005,.006,.003,.005]
    step=0
    out.mkdir()
    for epoch in range(epochs):
        begin=time.monotonic()
        total=0.
        # Shuffle contiguous groups of 8 to reduce non-sequential disk reads.
        ids=rng.permutation((len(y)+7)//8)
        ids=(8*ids[:,None]+np.arange(8)).ravel()
        ids=ids[ids<len(y)]
        temp=max(.32,.90-.13*epoch)
        for j in range(0,len(y),256):
            chunk=ids[j:j+256]
            inputs=[x[chunk] for x in xs]
            net,p,_=materialize(params,temp)
            z,tape=forward(inputs,net)
            loss,dz=objective(z,y[chunk],inputs[5],strength,wide)
            grads=backward(dz,tape,net,p,params[1],temp)
            del tape
            total+=float(loss)*len(z)
            step+=1
            for k,(a,g,lr) in enumerate(zip(params,grads,rates)):
                if k==0 and epoch>=epochs-3:
                    continue
                m[k]=.9*m[k]+.1*g
                v[k]=.999*v[k]+.001*g*g
                a-=lr*(1-.88*epoch/epochs)*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-7)
            np.clip(params[1],-4.,-.65,out=params[1])
            np.clip(params[2],-1.,.875,out=params[2])
            np.clip(params[3],-.85,.85,out=params[3])
            np.clip(params[4],-1.5,1.5,out=params[4])
        assert np.isfinite(total)
        _,_,body=materialize(params,temp)
        (out/f'epoch-{epoch+1}.bin').write_bytes(body)
        print(json.dumps(dict(key=key,epoch=epoch+1,cost=total/len(y),seconds=round(time.monotonic()-begin,2),
            sha256=hashlib.sha256(body).hexdigest())),flush=True)
    (out/'body.bin').write_bytes(body)


if __name__=='__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
