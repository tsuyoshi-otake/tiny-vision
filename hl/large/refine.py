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
(run/'wide').mkdir(exist_ok=True)
for f in ('pyramid.h','hog.h','adjust.h'):
    shutil.copyfile(here.parent/'wide'/f,run/'wide'/f)
short=json.load(open(run/'search.json'))['shortlist']
def variant(index=0,**kw):
    cfg={k:v for k,v in short[index].items() if k.isupper()}
    cfg.update(FIRST=188,FINE=0)
    cfg.update(kw)
    return cfg
configs=[variant(i) for i in range(len(short)) if short[i]['treesPerImage']<=200000]
configs.extend([variant(0,EARLY=-35,PROBE=-50,GATE=195000),
                variant(0,EARLY=-35,PROBE=-45,GATE=195000,FIRST=166,FINE=215),
                variant(0,EARLY=-25,PROBE=-50,GATE=205000,FIRST=155,FINE=200),
                variant(0,EARLY=-25,PROBE=-40,GATE=190000,FIRST=166,FINE=215,SMALL=0),
                variant(0,EARLY=-35,PROBE=-35,GATE=195000,FIRST=166,FINE=215,MIX=8,PRIOR=8,
                        R0=4,R1=4,R2=4,R3=4,WIDEN=-3,TRIM=4,TOP=0,BIAS=-60,NMS=36,SMALL=-20000),
                variant(0,EARLY=-30,PROBE=-45,GATE=190000,FIRST=166,FINE=215,MIX=8,
                        R0=4,R1=4,R2=4,R3=4,WIDEN=0,TRIM=0,TOP=0),
                variant(0,EARLY=-30,PROBE=-30,GATE=180000,FIRST=188,FINE=0,MIX=8,
                        R0=4,R1=4,R2=4,R3=4,WIDEN=0,TRIM=0,TOP=0)])
def score(item):
    number,cfg=item
    d=run/f'try-{number}'
    d.mkdir(exist_ok=True)
    for name in ('detect.c','forest.h','build.sh'):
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
    dict(R0=4,R1=4,R2=4,R3=4,PROBE=-38,GATE=190000),
    dict(R0=4,R1=4,R2=4,R3=4,PROBE=-50,GATE=195000,EARLY=-30),
    dict(R0=4,R1=4,R2=4,R3=4,PROBE=-38,GATE=185000,EARLY=-30,MIX=10),
    dict(R0=4,R1=4,R2=4,R3=4,PROBE=-35,GATE=190000,EARLY=-30,FIRST=155,FINE=194),
    dict(FIRST=166,FINE=215,GATE=190000,EARLY=-35,PROBE=-40),
    dict(FIRST=175,FINE=219,GATE=185000,PROBE=-40),
    dict(FIRST=158,FINE=203,GATE=190000,PROBE=-45),
    dict(GATE=195000,EARLY=-35,PROBE=-50,MIX=10),
    dict(NMS=28,PRIOR=8,GATE=190000,PROBE=-40,EARLY=-35),
    dict(NMS=44,GATE=190000,SMALL=0,EARLY=-30,PROBE=-40),
    dict(WIDEN=-1,MIX=10,TRIM=0),dict(WIDEN=-2,MIX=8,TRIM=0,PRIOR=5)
]]
with ThreadPoolExecutor(int(os.getenv('JOBS','5'))) as pool:
    results.extend(pool.map(score,enumerate(more,start=len(configs))))
best=max((x for x in results if 'config' in x),key=lambda x:x['f1ppm'])
(run/'selected.json').write_text(json.dumps(best['config'],indent=2)+'\n')
(run/'refine.json').write_text(json.dumps(results,indent=2)+'\n')
