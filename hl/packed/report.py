"""Verify saved photos, re-score all 540 and aggregate both timing passes.
No COCO download needed for replay. Run with --freeze DIR to import local logs.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hl.sprint.report import ARCHIVE, reference, accuracy, digest, load

RESULT = HERE/'results'
ARCH = RESULT/'photos.jsonl.gz'
MODELS = ('v264', 'v265')
NATIVE = '8309268f0eb1b68981c1871d8d7c5ceb64d0aaa5749c0a5ce922f7046d03e0c9'
HASHES = [[digest(HERE/p) for p in series] for series in (
    ['../sprint/tiny-vision-5k-v26.4.js','../../release/vision-5k-v26.bin','../sprint/photo-pool.cjs'],
    ['tiny-vision-5k-v26.5.js','vision-5k-v26.5.bin','photo-pool.cjs'])]


def paths():
    for j in range(540):
        yield f'check-wasm-1-0/{j}.json'
    for threads in (1,8):
        for turn in (0,1):
            for j in range(90):
                yield f'time-native-{threads}-{turn}/{j}.json'


def summary(x):
    # Each image has two paired trials. Keep both together and resample
    # ten-image blocks within each cohort. The 95% ranges describe this run.
    assert x.shape == (2,90,2) and (x>0).all()
    means=x.mean(axis=(0,1))
    rng=np.random.default_rng(265)
    total=0
    for group in [x[:,:50],x[:,50:]]:
        blocks=group.sum(axis=0).reshape(-1,10,2).sum(axis=1)
        total += blocks[rng.integers(len(blocks),size=(10000,len(blocks)))].sum(axis=1)
    interval=np.quantile(total[:,1]/total[:,0]-1,[.025,.975])
    return dict(meanMs=means.tolist(),change=means[1]/means[0]-1,block95=interval.tolist(),
                passesMs=x.mean(axis=1).tolist())


def verify_photos(refs,paired):
    data=gzip.decompress(ARCH.read_bytes()).splitlines()
    assert len(data)==900
    measurements={n:np.zeros((2,90,2,2)) for n in (1,8)}
    work=[[],[]]
    configs={}
    for key,line in zip(paths(),data,strict=True):
        rec=json.loads(line)
        ident=rec['identity']
        settings=ident['settings']
        assert settings['ledger']==ARCHIVE and settings['script']==digest(HERE/'photos.cjs')
        folder,file=key.split('/')
        j=int(file.split('.')[0])
        mode,backend,t,turn=folder.split('-')
        t,turn=int(t),int(turn)
        assert configs.setdefault(folder,settings)==settings
        assert [settings[k] for k in ('mode','backend','threads','pass')]==[mode,backend,t,turn]
        timed=mode=='time'
        r=(paired if timed else refs)[j]
        assert all(ident[k]==r[k] for k in ['id','i','rgba'])
        order=list(MODELS) if timed else ['v265']
        if (j+turn)%2:
            order.reverse()
        assert ident['order']==order==list(rec['results'])
        for name,v in rec['results'].items():
            cfg=settings['models'][name]
            assert [cfg[k] for k in ('js','model','pool')]==HASHES[MODELS.index(name)]
            assert cfg['native']==(NATIVE if timed else None)
            assert cfg['name']==('scan512' if timed else 'wasm')
            assert v['boxes']==r['candidate']['boxes'], r['id']
            if timed:
                measurements[t][turn,j,MODELS.index(name)]=[v['ns']/1e6,v['cpuUs']/1000]
        if timed and t==1:
            a,b=(rec['results'][m] for m in MODELS)
            assert (a['cells'],a['calls'])==(b['cells'],b['calls'])
            work[turn].append([a['cells'],a['calls']])
    assert work[0]==work[1]
    return {str(t):dict(wall=summary(x[:,:,:,0]),cpu=summary(x[:,:,:,1]))
            for t,x in measurements.items()},np.sum(work[0],axis=0).tolist()


def verify_other(paired):
    browser=load(RESULT/'browser.json')
    assert browser['ledger']==ARCHIVE and browser['models']==list(MODELS)
    assert browser['hashes']==[h[0] for h in HASHES]
    assert browser['weightHashes']==[h[1] for h in HASHES]
    previous=load(HERE/'../sprint/results/time-browser.json')['rows']
    for r,p,b in zip(paired[::5],previous,browser['rows'],strict=True):
        assert r['id']==p['id']==b['id'] and p['boxHash']==b['boxHash']
    assert browser['identical']==len(previous)==18
    timings=np.array([r['ms'] for r in browser['rows']])
    assert timings.shape==(18,2,2) and (timings>0).all()
    np.testing.assert_allclose(timings.mean(axis=(0,1)),browser['combined']['meanMs'])
    demo=load(RESULT/'demo.json')
    assert demo['passed'] and demo['modelSHA256']==HASHES[1][1]
    assert demo['htmlSHA256']==digest(HERE/'tiny-vision-5k-v26.5.html')
    prior=load(HERE/'../sprint/results/browser.json')['html']
    for k in ('id','count','boxesSHA256','overlaySHA256'):
        assert prior[k]==demo[k]
    return browser['combined'],verify_isolated(paired,False),verify_isolated(paired,True)


def verify_isolated(paired,shared):
    single=load(RESULT/('shared.json' if shared else 'isolated.json'))
    expected=[h+[NATIVE] for h in HASHES]
    if shared:
        expected[1][2]=digest(HERE/'shared-pool.cjs')
    assert single['hashes']==expected and single['ledger']==ARCHIVE
    assert len(single['groups'])==36
    times=np.zeros((2,90,2))
    hashes={}
    for k,g in enumerate(single['groups']):
        turn=k//18
        j=k%18//2
        model=(j+turn+k%2)%2
        assert [g['pass'],g['i'],g['start'],g['name']]==[turn,model,j*10,'scan512']
        assert len(g['rows'])==10
        for idx,r in enumerate(g['rows'],j*10):
            assert r['id']==paired[idx]['id']
            assert hashes.setdefault(idx,r['boxes'])==r['boxes']
            times[turn,idx,model]=r['ns']/1e6
    ss=summary(times)
    np.testing.assert_allclose(single['meanMs'],ss['meanMs'])
    return ss


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',type=Path)
    args=ap.parse_args()
    if args.freeze:
        ARCH.write_bytes(gzip.compress(b''.join((args.freeze/f).read_bytes() for f in paths()),mtime=0))
    refs=reference()
    paired=[r for r in refs if 'v262' in r]
    stats,work=verify_photos(refs,paired)
    scores,_=accuracy(refs)
    browser,isolated,shared=verify_other(paired)
    data=dict(archive=digest(ARCH),models=list(MODELS),identical=len(refs),accuracy=scores,
              node=stats,gridCells=work[0],scanCalls=work[1],chromium=browser,isolated8=isolated,shared8=shared)
    dest=RESULT/'summary.json'
    if args.freeze:
        dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    assert load(dest)==data
    print('540 exact. F1:', *(scores[g]['f1'] for g in ['fixed','fresh']))
    print('cells, calls:', work)
    for k,v in [('1',stats['1']['wall']),('8',stats['8']['wall']),('isolated',isolated),('shared',shared),('Chromium',browser)]:
        print(k,v)


if __name__=='__main__':
    main()
