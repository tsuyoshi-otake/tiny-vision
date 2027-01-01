"""Verify the fast package, linked timing ledgers and original per-photo timings."""
from pathlib import Path
from statistics import median
import hashlib,json,math
if not __debug__:raise SystemExit('Run without -O')
root=Path(__file__).resolve().parent
dest=root/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def close(v,w):assert math.isclose(v,w,rel_tol=1e-12),(v,w)
bundle={line.split()[1]:line.split()[0] for line in (dest/'fast.sha256').read_text().splitlines()}
size=sum((root/f).stat().st_size for f in bundle)
assert len(bundle)==8 and size<=500000 and all(sha(root/f)==h for f,h in bundle.items())
model=(root.parent/'wide/model.bin').read_bytes()
exe=root/'scout'
assert exe.read_bytes().count(model[:2048+61*320]+model[-61*192:])==1
assert (root/'verify-boxes').read_bytes().count((root/'cnn.f16').read_bytes())==1
assert sha(root/'head.f16')==read(dest/'head.json')['sha256']
assert sha(root/'cnn.f16')==read(dest/'tuning.json')['cnnSHA256']
print(size,'bytes, including native executables and both embedded models')
combined=[]
for stage in ['fixed','fresh','spot']:
    source=dest/(stage+'.json')
    a=read(source)
    b=read(dest/'fast'/source.name)
    cfg=b['settings']
    assert cfg['stage']==stage and cfg['live']==(stage!='fixed') and cfg['candidate']==bundle
    assert cfg['script']==sha(root/'fast-time.cjs') and cfg['source']==sha(source)
    assert cfg['manifest']==sha(dest/'fast.sha256') and cfg['repeats']==1
    for k in ('affinity','cpu','node','sharp','batch','warmup'):
        assert cfg[k]==a['settings'][k]
    original=a['settings']['candidate']['files']
    assert original.keys()-bundle.keys()=={'expand.cjs'} and bundle.keys()-original.keys()=={'fast.cjs'}
    assert all(original[k]==bundle[k] for k in original if k!='expand.cjs')
    state=digest(cfg)
    for i,(s,v) in enumerate(zip(a['rows'],b['rows'],strict=True)):
        state=digest([state,v])
        assert i==v['i'] and all(s[k]==v[k] for k in ('i','id','split','group','rgba','warmup'))
        assert v['ns']['original']==s['ns']['expanded'] and all(t>0 for t in v['ns'].values())
        if stage=='fixed':
            assert v['order']==['fast']
            assert all(v['ns'][k]==s['ns'][k] for k in ('v262','previous'))
        else:
            assert v['order']==['fast' if k=='expanded' else k for k in s['order']]
    assert state==b['checkpoint']
    assert set(b['results'])==({stage,'people','background'} if stage=='fresh' else {stage})
    for group,stats in b['results'].items():
        ns=[r['ns'] for r in b['rows'] if group==stage or r['group']==group]
        n=len(ns)
        assert stats['images']==n and stats['v262SeparatePass']==stats['previousSeparatePass']==(stage=='fixed')
        for k in ('previous','v262','original','fast'):
            t=sorted(r[k] for r in ns)
            close(stats[k]['meanMs'],sum(t)/1e6/n)
            close(stats[k]['totalMs'],sum(t)/1e6)
            close(stats[k]['medianMs'],median(t)/1e6)
            close(stats[k]['p95Ms'],t[math.ceil(.95*n)-1]/1e6)
        for k,key in [('v262','V262'),('previous','Previous'),('original','OriginalSeparatePass')]:
            close(stats['fastVs'+key],stats[k]['totalMs']/stats['fast']['totalMs'])
            if k!='original':assert stats['fasterThan'+key]==sum(r['fast']<r[k] for r in ns)
        print(group,n,'frames, %.3f ms, %.4fx v26.2'%(stats['fast']['meanMs'],stats['fastVsV262']))
    if stage!='spot':combined.extend(b['rows'])
assert len(combined)==700
total={k:sum(r['ns'][k] for r in combined) for k in ('v262','fast')}
print('Combined (mixed passes): %.3f ms, %.4fx v26.2'%(total['fast']/700e6,total['v262']/total['fast']))
