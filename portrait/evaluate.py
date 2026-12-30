"""Evaluate the chosen model and verify exact Python/JS parity on RGB input."""
from train import decode
from features import matrix,read
from pathlib import Path
from PIL import Image
import numpy as np
import argparse, csv, subprocess

def evaluate(root,model,split):
    a,b=dict(train=(0,504),dev=(504,672),test=(672,840))[split]
    mode,w,bias=decode(model.read_bytes())
    data,y=read(root,a,b)
    assert len(y)==b-a
    score=(matrix(data,mode)*16).astype(np.int64)@w+bias
    with (root/'labels.csv').open() as f:files=[r['file'] for r in list(csv.DictReader(f))[a:b]]
    p=subprocess.Popen(['node',str(Path(__file__).with_name('parity.cjs')),str(model)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for fn in files:
        with Image.open(root/fn) as im:
            assert im.size==(256,256)
            p.stdin.write(im.convert('RGBA').tobytes())
    p.stdin.close()
    js=np.array([int(t) for t in p.stdout.readlines()])
    assert p.wait()==0 and np.array_equal(js,score)
    pos=(score>0)
    truth=(y>0)
    print('Exact score agreement',split,len(y),'/',len(y))
    print('correct: Female',sum(truth & pos),'/',sum(truth),'Male', sum(~truth & ~pos),'/',sum(~truth))
    print('correct',sum(pos==truth),'/',len(y),'=',round(float(np.mean(pos==truth)),5))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--model',type=Path,default=Path(__file__).with_name('portrait.bin'))
    p.add_argument('--split',choices=['train','dev','test'],default='dev')
    args=p.parse_args()
    evaluate(args.root,args.model,args.split)
