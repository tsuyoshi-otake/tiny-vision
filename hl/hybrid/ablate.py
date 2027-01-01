"""Compare all frozen operating points on identical RGBAs, without reselection."""
import csv,json,sys
from pathlib import Path
import numpy as np
from report import HERE,SIZE,LABELS,score,load
out,dest=map(Path,sys.argv[1:3])
modes=['coarse','local','hybrid','rescue']
primary=load(HERE/'rank.json')['defaultMode']
assert primary=='rescue'
base=load(dest/'accuracy.json')['results']
pose=load(LABELS)
sets={'fixed':pose['val8']+pose['check8'],'fresh':load(HERE.parent/'holdout4/labels.json'),
      'unseen':load(HERE.parent/'holdout5/labels.json')}
controls=list(csv.DictReader((dest/'control/per-image.csv').open()))
rng=np.random.default_rng(20270106)
rows=[];splits={};draws=[]
keys=['hl','v262',*modes]

def metrics(s):
    gt=s[...,0]
    return {k:2*s[...,i+1]/np.maximum(1,gt+s[...,i+1]+s[...,i+2]) for i,k in zip(range(0,2*len(keys),2),keys)}

def summarize(name,data,boot):
    totals=data.sum(0)
    f1=metrics(totals)
    assert base[name]['hybrid']['f1']==f1[primary]
    assert base[name]['v262']['f1']==f1['v262']
    sample=metrics(boot)
    result=dict(images=len(data),people=int(totals[0]),f1=f1,pairedDifferences={})
    result['counts']={}
    for i,m in enumerate(keys):
        tp,fp=map(int,totals[2*i+1:2*i+3])
        result['counts'][m]=dict(tp=tp,fp=fp,fn=int(totals[0])-tp,precision=tp/(tp+fp or 1),recall=tp/int(totals[0]))
    for left,right in [('local','v262'),('hybrid','v262'),('local','hybrid'),('local','hl'),('local','coarse'),
                       ('rescue','hl'),('rescue','local'),('hybrid','coarse'),('rescue','coarse'),('rescue','hybrid')]:
        deltas=100*(sample[left]-sample[right])
        result['pairedDifferences'][left+'-'+right]=dict(points=100*(f1[left]-f1[right]),
            bootstrap95=np.percentile(deltas,[2.5,97.5]).round(4).tolist())
    return result

arrays=[]
for name,labels in sets.items():
    ledger=load(out/'bench'/(name+'.json'))
    a=[]
    for g,ref in zip(labels,ledger['rows'],strict=True):
        k=f"{g['id']:012d}.json"
        frame=load(out/name/'ablation'/k)
        assert frame['id']==ref['id']==g['id'] and frame['rgba']==ref['rgba']
        assert frame[primary]==load(out/name/'hybrid'/k)['boxes']
        c=controls[len(rows)]
        assert c['split']==name and int(c['id'])==g['id'] and int(c['people'])==len(g['gt'])
        row=dict(split=name,id=g['id'],people=len(g['gt']),hl_tp=int(c['tp']),hl_fp=int(c['fp']))
        reference=load(out/name/'base'/k)
        assert reference['rgba']==frame['rgba']
        found,fp,_,_=score(g,reference['boxes'])
        row.update(v262_tp=len(found),v262_fp=fp)
        for m in modes:
            found,fp,ignored,_=score(g,frame[m])
            row[m+'_tp']=len(found);row[m+'_fp']=fp
        rows.append(row)
        a.append(list(row.values())[2:])
    a=np.asarray(a,dtype=np.int64)
    arrays.append(a)
    boot=np.vstack([a[rng.integers(len(a),size=(100,len(a)))].sum(1) for _ in range(100)])
    draws.append(boot)
    splits[name]=summarize(name,a,boot)
assert len(rows)==len(controls)==sum(SIZE.values())
splits['combined']=summarize('combined',np.vstack(arrays),sum(draws))
(dest/'ablation.json').write_text(json.dumps(dict(defaultMode=primary,seed=20270106,draws=10000,results=splits),indent=2)+'\n')
with (dest/'ablation.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
for name,item in splits.items():print(name,item['f1'])
