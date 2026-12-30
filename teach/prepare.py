from pathlib import Path
from PIL import Image
import numpy as np, json, os
def split(n):
    return 'test' if n%5==0 else 'val' if n%10==3 else 'train'
def read(root):
    corpus=[]
    for file in sorted((Path(root)/'PNGImages').glob('*.png')):
        mfile=file.parent.parent/'PedMasks'/(file.stem+'_mask.png')
        a=np.array(Image.open(mfile))
        gt=[]
        for i in np.unique(a)[1:]:
            y,x=np.where(a==i)
            gt.append(dict(x=int(x.min()),y=int(y.min()),w=int(np.ptp(x)+1),h=int(np.ptp(y)+1),id=int(i)))
        corpus.append(dict(name=file.stem,file=str(file.resolve()),gt=gt,mask=str(mfile.resolve()),split=split(int(file.stem[-3:]))))
    assert len(corpus)==170
    return corpus
if __name__=='__main__':
    d=read('data/PennFudanPed')
    for s in ['train','val','test']:
        q=[o for o in d if o['split']==s]
        print(s,len(q),sum(len(o['gt']) for o in q))
    out=Path(os.environ.get('WORK','/tmp/ped'));out.mkdir(exist_ok=True)
    (out/'set.json').write_text(json.dumps(d))
