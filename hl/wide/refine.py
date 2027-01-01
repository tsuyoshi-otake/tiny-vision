"""Measure the proposed programs on the development set, including the full pyramid."""
import hashlib, json, os, shutil, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from export import emit

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from dev import iou
root,run=map(Path,sys.argv[1:3])
run=run.resolve()
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
labels=json.loads(buf)[::10]
assert len(labels)==180
people=sum(len(g['gt']) for g in labels)
frames=[]
for g in labels:
    with Image.open(root/'data'/f"{g['id']:012d}.jpg") as im:
        frames.append(struct.pack('<II',*im.size)+im.convert('RGBA').tobytes())
shutil.copyfile(here.parent/'hl.ld',run/'hl.ld')
(run/'round2').mkdir(exist_ok=True)
shutil.copyfile(here.parent/'round2'/'rules.h',run/'round2'/'rules.h')
short=json.load(open(run/'search.json'))['shortlist']
def variant(index=0,**kw):
    cfg={k:v for k,v in short[index].items() if k.isupper()}
    cfg.update(FIRST=188,FINE=0)
    cfg.update(kw)
    return cfg
configs=[variant(i) for i in range(len(short))]
configs.extend([variant(EARLY=-30),variant(EARLY=-20,GATE=200000),
    variant(1,FIRST=166,FINE=215),variant(1,FIRST=160,FINE=198),
    variant(1,FIRST=166,FINE=215,SMALL=10000,TRIM=0,BIAS=0),
    variant(EARLY=-25,GATE=200000,FIRST=166,FINE=215),
    variant(EARLY=-30,GATE=190000,FIRST=166,FINE=215,R2=4),
    variant(EARLY=-30,GATE=190000,FIRST=188,FINE=0,R2=4),
    variant(EARLY=-20,GATE=205000,FIRST=166,FINE=215,R2=4,MIX=8,TRIM=0),
    variant(1,GATE=190000,EARLY=-25,SMALL=10000,TRIM=0,BIAS=0)])
def score(item):
    number,cfg=item
    d=run/f'try-{number}'
    d.mkdir(exist_ok=True)
    for name in ('detect.c','pyramid.h','hog.h','forest.h','adjust.h','build.sh'):
        shutil.copyfile(here/name,d/name)
    emit(run,dict(cfg,CUTOFF=cfg['CUTOFF']-60000),d)
    build=subprocess.run(['sh','build.sh'],cwd=d,capture_output=True,text=True)
    if build.returncode:
        if 'AssertionError:' not in build.stderr:raise RuntimeError(build.stderr)
        return dict(index=number,tooLarge=build.stderr.strip().split()[-1])
    scores=[]
    times=[]
    with subprocess.Popen([d/'person'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        for data,g in zip(frames,labels,strict=True):
            t=time.monotonic_ns()
            child.stdin.write(data)
            child.stdin.flush()
            count,=struct.unpack('<i',child.stdout.read(4))
            boxes=child.stdout.read(count*20)
            times.append(time.monotonic_ns()-t)
            left=g['gt'][:]
            for box in struct.iter_unpack('<5i',boxes):
                q,i=max([(iou(a,box),i) for i,a in enumerate(left)]+[(0,-1)])
                if q>=.5:
                    left.pop(i)
                    scores.append((box[4],1))
                elif not any(iou(a,box)>=.5 for a in g['ignore']):
                    scores.append((box[4],0))
        child.stdin.close()
        assert child.wait()==0
    scores.sort(reverse=True)
    tp=0
    best=(-1,)
    for i,(threshold,ok) in enumerate(scores,1):
        tp+=ok
        if i==len(scores) or scores[i][0]!=threshold:
            best=max(best,(2000000*tp//(people+i),threshold,tp,i-tp))
    f,cut,tp,fp=best
    mean=sum(times)//len(times)
    print(number,f,cut,tp,fp,mean//1000,flush=True)
    return dict(index=number,config=dict(cfg,CUTOFF=cut),people=people,tp=tp,fp=fp,
                f1ppm=f,scanMeanNs=mean,scanBytes=(d/'person').stat().st_size)
with ThreadPoolExecutor(int(os.getenv('JOBS','5'))) as pool:
    results=list(pool.map(score,enumerate(configs)))
# Second generation. Walk the winning schedule's neighbouring capacities,
# including prefixes close to the exact 100,000-byte deployment limit.
parent=max((x for x in results if 'config' in x),key=lambda x:x['f1ppm'])
more=[dict(parent['config'],**overrides) for overrides in [
    dict(R2=5,R3=4),dict(R1=4,R2=5,R3=4),dict(R1=5,R2=4,R3=4),
    dict(R1=4,R2=5,R3=4,EARLY=-50,GATE=195000),
    dict(R1=3,R2=5,R3=4,MIX=10,PRIOR=5,TRIM=0),
    dict(R1=4,R2=4,R3=4,SMALL=0,PRIOR=12,WIDEN=0,TOP=-2),
    dict(R0=5,R1=5,R2=5,R3=3,NMS=32,GATE=190000),
    dict(R2=5,R3=4,FIRST=155,FINE=190,SMALL=10000),
    dict(GATE=195000,EARLY=-40,MIX=10),dict(NMS=28,PRIOR=12),
    dict(NMS=44,GATE=190000,SMALL=0,EARLY=-40),dict(WIDEN=-1,MIX=10,TRIM=0)
]]
with ThreadPoolExecutor(int(os.getenv('JOBS','5'))) as pool:
    results.extend(pool.map(score,enumerate(more,start=len(configs))))
best=max((x for x in results if 'config' in x),key=lambda x:x['f1ppm'])
(run/'selected.json').write_text(json.dumps(best['config'],indent=2)+'\n')
(run/'refine.json').write_text(json.dumps(results,indent=2)+'\n')
