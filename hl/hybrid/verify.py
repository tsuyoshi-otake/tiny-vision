"""Recompute published totals from per-image files without downloading any photographs."""
import csv,hashlib,json,math,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
folder=here/'results'
def read(f):return json.loads((folder/f).read_bytes())
def sha(f):return hashlib.sha256((here/f).read_bytes()).hexdigest()
def compare(a,b):assert math.isclose(a,b,rel_tol=1e-12),(a,b)
files=dict(line.split()[::-1] for line in (folder/'frozen.sha256').read_text().splitlines())
assert len(files)==6 and all(sha(file)==v for file,v in files.items())
total=sum((here/name).stat().st_size for name in files)
assert total<=500000
compute=read('compute.json')
assert all(sha(file)==v for file,v in compute['sha256'].items())
assert read('control/accuracy.json')['settings']['script']==sha('control.cjs')
main=read('accuracy.json')['results']
other=read('ablation.json')['results']
timing=read('timing.json')
assert timing['script']==sha('timing.cjs')
data=list(csv.DictReader((folder/'ablation.csv').open()))
detail=list(csv.DictReader((folder/'per-image.csv').open()))
assert len(data)==len({r['id'] for r in data})==len(detail)==815
extra=[]
for key in ('fixed','fresh','unseen','combined'):
    rows=[r for r in data if key=='combined' or r['split']==key]
    times=[r for r in detail if key=='combined' or r['split']==key]
    official=main[key];test=other[key]
    assert len(rows)==len(times)==test['images']==official['images']
    if key!='combined':
        ledger=read(key+'.json')
        assert all(sha(f)==h for f,h in ledger['settings']['candidate'].items())
        assert ledger['settings']['script']==sha('benchmark.cjs')
        assert [r['id'] for r in ledger['rows']]==[int(t['id']) for t in times]
        later=timing['results'][key]
        assert later['archivedV262']==(key!='unseen')
        extra.extend(later['rows'])
        trial=later['rows'];summary=later['summary']
    else:
        trial=extra;summary=timing['combined']
    assert [int(r['id']) for r in rows]==[int(r['id']) for r in times]==[r['id'] for r in trial]
    gt=sum(int(r['people']) for r in rows)
    assert gt==official['people']==test['people']
    for mode,f1 in test['f1'].items():
        tp,fp=(sum(int(r[mode+'_'+k]) for r in rows) for k in ('tp','fp'))
        compare(2*tp/(gt+tp+fp),f1)
        if mode in ('rescue','v262'):compare(f1,official['hybrid' if mode=='rescue' else mode]['f1'])
        if mode=='hl':compare(f1,read('control/accuracy.json')['results'][key]['f1'])
    for mode in ('v262','hybrid'):
        compare(sum(int(r[mode+'_ns']) for r in times)/1e6,official['timing'][mode]['totalMs'])
    for mode in ('v262','hybrid','local'):
        elapsed=sorted(r['ns'][mode] for r in trial)
        assert min(elapsed)>0
        compare(sum(elapsed)/1e6,summary[mode]['totalMs'])
        compare(sum(elapsed)/1e6/len(elapsed),summary[mode]['meanMs'])
        compare(statistics.median(elapsed)/1e6,summary[mode]['medianMs'])
        compare(elapsed[math.ceil(.95*len(elapsed))-1]/1e6,summary[mode]['p95Ms'])
        if mode!='v262':compare(summary['v262']['totalMs']/summary[mode]['totalMs'],summary[mode]['speedup'])
    print(key,gt,{k:round(100*f,2) for k,f in test['f1'].items()})
print(total,'bytes, verified 815 images')
