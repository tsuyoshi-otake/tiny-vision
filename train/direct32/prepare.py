"""Precompute frozen B features from the lossless full30 descriptor cache."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from scipy.special import expit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'full30'))
from network import bases, conv

def prepare(src, out):
    with src.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == 'a1c5efbebc62bf9fb709030892584499d08628ee65e7a3069bfd6407d3a4482a'
    rows = np.memmap(src, '<f4', 'r', shape=(68633,2168))
    out.mkdir()
    layers, head, bias = bases()[2]
    np.save(out/'labels.npy',rows[:,:8])
    sinks = []
    for j in range(0,len(rows),256):
        sl = slice(j,j+256)
        x = rows[sl,8:].reshape(-1,15,9,16)
        for i in range(6):
            if i==5:
                x = x.reshape(-1,16) @ head + bias
            if j==0:
                print(i,x.shape, x.std(), flush=True)
                sinks.append(np.lib.format.open_memmap(out/f'{i}.npy','w+','f',shape=(len(rows),*x.shape[1:])))
            sinks[i][sl]=x
            if i<5:
                z=conv(x,layers[i])
                x=z*expit(z)
    for s in sinks:
        s.flush()
    print('B descriptors ready',len(rows))

if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
