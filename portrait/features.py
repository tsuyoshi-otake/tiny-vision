"""Fixed, mirror-invariant descriptors for aligned portrait images."""
import numpy as np
from PIL import Image
from pathlib import Path
import csv

def get_pixels(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float64)
    h,w=a.shape[:2]
    x=(np.arange(256)*2+1)*w//512
    y=(np.arange(256)*2+1)*h//512
    return a[y[:, None],x].reshape(64,4,64,4,3).mean(axis=(1,3))

def pool(x,n):
    k=64//n
    return x.reshape(n,k,n,k).mean(axis=(1,3))

def scaled(m,eps):
    z=(m - m.mean())/(m.std()+eps)
    z=(z + z[:,::-1])[:,:m.shape[1]//2]*.5
    return np.floor(z.ravel()*16+.500000001).astype(np.int16)

def maps(im):
    r,g,b=get_pixels(im).transpose(2,0,1)
    l=(r+g+b)/3.
    dy,dx=map(abs,np.gradient(l))
    energy=np.hypot(dx,dy)
    return {
        'L':scaled(pool(l,8),1),
        'H':scaled(pool(l,16),1),
        'R':scaled(pool(r-g,8),1),
        'B':scaled(pool(b-g,8),1),
        'S':scaled(pool(np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b),8),1),
        'X':scaled(np.log1p(pool(dx,8)),.1),
        'Y':scaled(np.log1p(pool(dy,8)),.1),
        'E':scaled(np.log1p(pool(energy,8)),.1),
        'D':scaled(np.log1p(pool(dx,8))-np.log1p(pool(dy,8)),.1),
        'A':scaled(np.log1p(pool(energy,16)),.1),
        'C':scaled(pool(r-g,16),1),
        'I':scaled(pool(b-g,16),1),
    }

def read(root, start=0, end=504):
    root=Path(root)
    with (root/'labels.csv').open() as f:rows=list(csv.DictReader(f))[start:end]
    desc=[]
    for row in rows:
        with Image.open(root/row['file']) as im:desc.append(maps(im))
    return {k:np.stack([d[k] for d in desc]) for k in desc[0]}, np.asarray([1 if r['label']=='Female' else -1 for r in rows])

def matrix(d, use):
    return np.hstack([d[k] for k in use]).astype(float)/16
