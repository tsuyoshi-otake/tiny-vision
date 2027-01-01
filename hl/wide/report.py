"""Check three-way detections on the same photo IDs and summarize paired changes in F1."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'round2'))
from summarize import load, match, digest, LABELS, GROUPS
previous,run,dest=map(Path,sys.argv[1:4])
dest.mkdir(parents=True,exist_ok=True)
fixed=load(LABELS)
sources={
    'fixed':(fixed['val8']+fixed['check8'],previous/'newhl/fixed',run/'fixed'),
    'fresh2':(load(here.parent/'holdout2/labels.json'),previous/'newhl/fresh',run/'fresh'),
    'fresh3':(load(here.parent/'holdout3/labels.json'),run/'third/small',run/'third/wide')
}
models=['v262','small','wide']
rng=np.random.default_rng(20270103)
def bootstrap(rows):
    fields=['people','small_tp','small_fp','wide_tp','wide_fp']
    a=np.array([[r[k] for k in fields] for r in rows],np.int64)
    n=len(a)
    return np.vstack([a[rng.integers(n,size=(100,n))].sum(axis=1) for _ in range(100)])
def stats(rows,boot):
    def total(k):return sum(r[k] for r in rows)
    people=total('people')
    report=dict(images=len(rows),people=people)
    for m in models:
        tp,fp=total(m+'_tp'),total(m+'_fp')
        report[m]=dict(tp=tp,fp=fp,fn=people-tp,ignored=total(m+'_ignored'),
            precision=tp/(tp+fp),recall=tp/people,f1=2*tp/(people+tp+fp))
    n,a,b,c,d=boot.T
    delta=200*(c/(n+c+d)-a/(n+a+b))
    report['changeVsSmall']=dict(deltaPoints=100*(report['wide']['f1']-report['small']['f1']),
        pairedImageBootstrap95=np.percentile(delta,[2.5,97.5]).round(4).tolist(),
        gained=total('gained'),lost=total('lost'))
    report['groups']={k:dict(people=total(k),**{m:total(m+'_'+k) for m in models}) for k in GROUPS}
    return report
table=[]
summary={}
draws={}
parts={}
for name,(labels,small,wide) in sources.items():
    rows=[]
    for folder,exe in [(small,here.parent/'round2/person'),(wide,here/'person')]:
        data=load(folder/'totals.json')
        assert data['settings']['executable']==digest(exe)
        assert data['settings']['bytes']==exe.stat().st_size
    for i,g in enumerate(labels):
        filename=f"{g['id']:012d}.json"
        a,b=load(small/filename),load(wide/filename)
        assert a['id']==b['id']==g['id'] and a['i']==b['i']==i
        for key in ['source','v262','w','h','jpeg','rgba','split']:assert a[key]==b[key]
        r=dict(split=name,id=g['id'],people=len(g['gt']))
        groups={k:{j for j,box in enumerate(g['gt']) if box[4]&bit} for k,bit in GROUPS.items()}
        r.update({k:len(v) for k,v in groups.items()})
        hits={}
        for m,record in zip(models,[a['v262'],a['hl'],b['hl']]):
            hits[m],_=match(g,record)
            for k in ['tp','fp','ignored']:r[m+'_'+k]=record[k]
            for k,v in groups.items():r[m+'_'+k]=len(v&hits[m])
        r.update(gained=len(hits['wide']-hits['small']),lost=len(hits['small']-hits['wide']))
        rows.append(r)
    table.extend(rows)
    parts[name]=rows
    draws[name]=bootstrap(rows)
    summary[name]=stats(rows,draws[name])
    for m,folder,tag in [('small',small,'hl'),('wide',wide,'hl'),('v262',wide,'v262')]:
        reference=load(folder/'totals.json')['results']['combined'][tag]
        assert all(summary[name][m][k]==reference[k] for k in ('tp','fp','fn','ignored','f1'))
assert len(table)==len({r['id'] for r in table})==900
summary['fixedPlusNew']=stats(parts['fixed']+parts['fresh3'],draws['fixed']+draws['fresh3'])
summary['all']=stats(table,sum(draws.values()))
with (dest/'per-image.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
(dest/'accuracy.json').write_text(json.dumps(dict(seed=20270103,bootstrapDraws=10000,results=summary),indent=2)+'\n')
for name,report in summary.items():
    print(name,[round(100*report[m]['f1'],3) for m in models],report['changeVsSmall'],report['groups']['small'])
