"""Recheck the distributed model, pipe boundaries, ledgers and published results offline."""
import csv,hashlib,json,math,struct,subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
dest=root/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def close(v,w):assert math.isclose(v,w,rel_tol=1e-12),(v,w)

if not __debug__:raise SystemExit('Please run without Python optimization')
manifest={root/line.split()[1]:line.split()[0] for line in (dest/'frozen.sha256').read_text().splitlines()}
assert len(manifest)==10 and all(sha(p)==v for p,v in manifest.items())
n=sum(p.stat().st_size for p in manifest)
assert n<=500000
assert read(root/'local.json')==read(root.parent/'hybrid/rank.json')['local']
exe=root/'verify-boxes'
weights=(root/'cnn.f16').read_bytes()
assert len(weights)==107500 and exe.read_bytes().count(weights)==1
assert sha(root.parent/'hybrid/propose')=='28949d5f12cfe0c77b42a08683d0a621e1b235905994ffc6f44ccabe6d50ab7d'
for data in [bytes(12),struct.pack('<III',641,1,1),struct.pack('<III',1,1,25),b'x',struct.pack('<III',1,1,1)]:
    assert subprocess.run([exe],input=data,capture_output=True,timeout=5).returncode!=0
test=struct.pack('<III4f',1,1,1,0,0,1,1)+bytes(4)
answer=subprocess.check_output([exe],input=test*2,timeout=5)
assert len(answer)==48 and answer[:24]==answer[24:]
assert all(math.isfinite(x) for x in struct.unpack('<12f',answer))
print(n,'bytes. 10 hashes, embedded weights, invalid frames and repeated inference passed.')
report=read(dest/'accuracy.json')
rows=list(csv.DictReader((dest/'per-image.csv').open()))
assert len(rows)==len({r['id'] for r in rows})==700
for name in ['fixed','fresh','spot']:
    p=dest/(name+'.json')
    assert sha(p)==report['ledgerSHA256'][name]
    ledger=read(p)
    cfg=ledger['settings']
    assert cfg['script']==sha(root/'benchmark.cjs')
    assert all(sha(root/f)==v for f,v in cfg['candidate'].items())
    state=digest(cfg)
    for r in ledger['rows']:state=digest([state,r])
    assert state==ledger['checkpoint']
    selected=rows[:50] if name=='spot' else [r for r in rows if r['split']==name]
    assert [r['id'] for r in ledger['rows']]==[int(r['id']) for r in selected]
    if name=='spot':
        for m in ('v262','local','refined'):
            close(sum(r['ns'][m] for r in ledger['rows'])/50e6,report['spotTiming'][m]['meanMs'])
    else:
        for a,b in zip(selected,ledger['rows'],strict=True):
            assert all(int(a[m+'_ns'])==b['ns'][m] for m in ('v262','local','refined'))
for name,s in report['results'].items():
    group=[r for r in rows if name=='combined' or r['split']==name or r['split']=='fresh' and r['group']==name]
    assert len(group)==s['images']
    gt=sum(int(r['people']) for r in group)
    assert gt==s['people']
    for mode in ('v262','local','refined'):
        values=s[mode]
        for k in ('tp','fp','fn','ignored','distant_fp','partial_fp','duplicate_fp'):
            assert values[k]==sum(int(r[mode+'_'+k]) for r in group)
        tp,fp=values['tp'],values['fp']
        if gt:close(values['f1'],2*tp/(gt+tp+fp))
        else:assert values['f1'] is None
        close(sum(int(r[mode+'_ns']) for r in group)/1e6/len(group),s['timing'][mode]['meanMs'])
    close(s['timing']['v262']['meanMs']/s['timing']['refined']['meanMs'],s['timing']['refinedVsV262'])
    print(name,len(group),'images, refined',s['refined']['tp'],'TP',s['refined']['fp'],'FP')
print('Verified 700 unique photos and the separate live replay of 50 fixed photos.')

# The parallel implementation has a separate manifest and a second timing pass.
from statistics import median
bundle={line.split()[1]:line.split()[0] for line in (dest/'parallel.sha256').read_text().splitlines()}
size=sum((root/f).stat().st_size for f in bundle)
assert len(bundle)==9 and size<=500000 and all(sha(root/f)==h for f,h in bundle.items())
model=(root.parent/'wide/model.bin').read_bytes()
exe=root/'shards'
assert exe.read_bytes().count(model[:2048+61*320]+model[-61*192:])==1
for packet in [b'x',bytes(8),struct.pack('<II',641,32),struct.pack('<II',1,1)]:
    assert subprocess.run([exe],input=packet,capture_output=True,timeout=5).returncode!=0
frames=b''.join(struct.pack('<II',w,h)+hashlib.shake_128(str(w).encode()).digest(4*w*h)
                for w,h in [(1,1),(289,461),(640,432),(432,640),(640,640)])
def run(p):return subprocess.check_output([p],input=frames*2,timeout=20)
assert run(exe)==run(root.parent/'hybrid/propose')
print(size,'bytes. 9 hashes, embedded forest, framing checks and serial/parallel comparison passed.')
combined=[]
for stage in ['fixed','fresh','spot']:
    source=dest/(stage+'.json')
    a=read(source)
    b=read(dest/'parallel'/source.name)
    cfg=b['settings']
    assert cfg['stage']==stage and cfg['live']==(stage!='fixed') and cfg['candidate']==bundle
    assert cfg['script']==sha(root/'parallel-time.cjs') and cfg['source']==sha(source)
    assert cfg['manifest']==sha(dest/'parallel.sha256') and cfg['repeats']==1
    for k in ('affinity','cpu','node','sharp','batch','warmup'):
        assert cfg[k]==a['settings'][k]
    state=digest(cfg)
    for i,(s,v) in enumerate(zip(a['rows'],b['rows'],strict=True)):
        state=digest([state,v])
        assert i==v['i'] and all(s[k]==v[k] for k in ('i','id','split','group','rgba','warmup'))
        assert v['ns']['serial']==s['ns']['refined'] and all(t>0 for t in v['ns'].values())
        if stage=='fixed':
            assert v['order']==['parallel']
            assert all(v['ns'][k]==s['ns'][k] for k in ('v262','local'))
        else:
            assert v['order']==['parallel' if k=='refined' else k for k in s['order']]
    assert state==b['checkpoint']
    assert set(b['results'])==({stage,'people','background'} if stage=='fresh' else {stage})
    for group,stats in b['results'].items():
        ns=[r['ns'] for r in b['rows'] if group==stage or r['group']==group]
        n=len(ns)
        assert stats['images']==n and stats['v262SeparatePass']==stats['localSeparatePass']==(stage=='fixed')
        for k in ('local','v262','serial','parallel'):
            t=sorted(r[k] for r in ns)
            close(stats[k]['meanMs'],sum(t)/1e6/n)
            close(stats[k]['totalMs'],sum(t)/1e6)
            close(stats[k]['medianMs'],median(t)/1e6)
            close(stats[k]['p95Ms'],t[math.ceil(.95*n)-1]/1e6)
        for k,key in [('v262','V262'),('local','Local'),('serial','SerialSeparatePass')]:
            close(stats['parallelVs'+key],stats[k]['totalMs']/stats['parallel']['totalMs'])
            if k!='serial':assert stats['fasterThan'+key]==sum(r['parallel']<r[k] for r in ns)
        print(group,n,'frames, %.3f ms, %.4fx v26.2'%(stats['parallel']['meanMs'],stats['parallelVsV262']))
    if stage!='spot':combined.extend(b['rows'])
assert len(combined)==700
total={k:sum(r['ns'][k] for r in combined) for k in ('v262','parallel')}
print('Combined (mixed passes): %.3f ms, %.4fx v26.2'%(total['parallel']/700e6,total['v262']/total['parallel']))
