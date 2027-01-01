"""Verify saved outputs, re-match COCO GT, and compare F1 by resampling entire images."""
from pathlib import Path
import sys,csv,json
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'round2'))
from summarize import GROUPS, LABELS, load, match, digest
out,dest=map(Path,sys.argv[1:3])
dest.mkdir(exist_ok=True,parents=True)
pose=load(LABELS)
sets={'fixed':pose['val8']+pose['check8'],'fresh':load(here.parent/'holdout4/labels.json')}
executables={'tiny':'round2','wide':'wide','large':'large'}
models=['v262',*executables]
rng=np.random.default_rng(20270104)
def samples(rows):
    a=np.array([[row[q] for q in ('people','wide_tp','wide_fp','large_tp','large_fp')] for row in rows],np.int64)
    n=len(a)
    return np.vstack([a[rng.integers(n,size=(100,n))].sum(axis=1) for _ in range(100)])
def summary(rows,draws):
    def total(key):return sum(row[key] for row in rows)
    people=total('people')
    s=dict(images=len(rows),people=people)
    for k in models:
        tp,fp=total(k+'_tp'),total(k+'_fp')
        s[k]=dict(tp=tp,fp=fp,fn=people-tp,ignored=total(k+'_ignored'),distant_fp=total(k+'_distant'),precision=tp/(tp+fp),
                  recall=tp/people,f1=2*tp/(people+tp+fp))
    n,a,b,c,d=draws.T
    delta=200*(c/(n+c+d)-a/(n+a+b))
    s['vs100KB']=dict(deltaPoints=100*(s['large']['f1']-s['wide']['f1']),
        pairedImageBootstrap95=np.percentile(delta,[2.5,97.5]).round(4).tolist(),
        gained=total('gained'),lost=total('lost'))
    s['groups']={k:dict(people=total(k),**{m:total(m+'_'+k) for m in models}) for k in GROUPS}
    return s
all_rows=[]
results={}
boot=[]
for name,labels in sets.items():
    base=out/name
    rows=[]
    for k,folder in executables.items():
        exe=here.parent/folder/'person'
        st=load(base/k/'totals.json')['settings']
        assert (st['executable'],st['bytes'])==(digest(exe),exe.stat().st_size)
        assert st['labels']==digest(LABELS if name=='fixed' else here.parent/'holdout4/labels.json')
    for i,g in enumerate(labels):
        key=f"{g['id']:012d}.json"
        baseline=load(base/'base'/key)
        row=dict(split=name,id=g['id'],people=len(g['gt']))
        groups={k:{j for j,b in enumerate(g['gt']) if b[4]&flag} for k,flag in GROUPS.items()}
        row.update({k:len(v) for k,v in groups.items()})
        records={}
        for model in executables:
            record=load(base/model/key)
            assert record['source']==digest(base/'base'/key)
            assert record['i']==i and record['id']==g['id']
            for field in ['id','jpeg','rgba','w','h']:assert record[field]==baseline[field]
            assert record['v262']['boxes']==baseline['boxes']
            assert records.setdefault('v262',record['v262'])==record['v262']
            records[model]=record['hl']
        hits={}
        for m,record in records.items():
            hits[m],row[m+'_distant']=match(g,record)
            for k in ('tp','fp','ignored'):row[m+'_'+k]=record[k]
            for k,ids in groups.items():row[m+'_'+k]=len(hits[m]&ids)
        row.update(gained=len(hits['large']-hits['wide']),lost=len(hits['wide']-hits['large']))
        rows.append(row)
    all_rows.extend(rows)
    boot.append(samples(rows))
    results[name]=summary(rows,boot[-1])
    for m in models:
        report=load(base/('large' if m=='v262' else m)/'totals.json')['results']['combined']
        readback=report['v262' if m=='v262' else 'hl']
        assert all(readback[k]==results[name][m][k] for k in ('tp','fp','fn','ignored','f1'))
assert len(all_rows)==len({r['id'] for r in all_rows})==700
results['combined']=summary(all_rows,sum(boot))
with (dest/'per-image.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
(dest/'accuracy.json').write_text(json.dumps(dict(seed=20270104,bootstrapDraws=10000,results=results),indent=2)+'\n')
for k,row in results.items():
    print(k,[(m,round(row[m]['f1']*100,2),row[m]['tp'],row[m]['fp']) for m in models],row['vs100KB'])
