"""Cache windows for new decision rules. Only train2017 training & development inputs."""
from pathlib import Path
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import json,hashlib,sys
from PIL import Image

root,run=map(Path,sys.argv[1:3])
lib=ct.CDLL(str(run.resolve()/'patches.so'))
I,P=ct.c_int,ct.c_void_p
lib.extract.argtypes=[P,I,I,P,P,I]
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
rows=json.loads(buf)
front=json.loads((run/'front.json').read_text())
best=max((r for r in front if r['bits']==6),key=lambda r:r['devF1Percent'])
print(best,flush=True)
w=np.fromfile(run/best['name'],np.int8)
assert w.size==2048
w.tofile(run/'selected')
def gather(g):
    with Image.open(root/'data'/f"{g['id']:012d}.jpg") as im:
        frame=np.asarray(im.convert('RGBA'))
    h,width=frame.shape[:2]
    assert h==g['height'] and width==g['width'] and 0<width<=640 and 0<h<=640
    out=np.empty((cap,2096),dtype=np.uint8)
    n=lib.extract(frame.ctypes.data,width,h,w.ctypes.data,out.ctypes.data,cap)
    scores=out[:n,:48].view('<i4')[:,4]
    return out[np.argsort(-scores,kind='stable')]

with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv)>3 else 7) as pool:
    for split,cap in [('dev',1024),('train',152)]:
        items=[g for i,g in enumerate(rows) if (i%10==0)==(split=='dev')]
        with (run/(split+'.patch')).open('wb') as f:
            counts=[]
            for batch in pool.map(gather,items):
                counts.append(len(batch))
                batch.tofile(f)
                if len(counts)%300==0:print(split,len(counts),sum(counts),flush=True)
        np.save(run/(split+'.npy'),np.array(counts,dtype=np.int32))
        print(split,len(counts),sum(counts),flush=True)
