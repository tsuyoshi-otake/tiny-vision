"""Recompute the summary and paired percentile intervals with a fixed RNG."""
from pathlib import Path
import numpy as np, json, csv
root=Path('results')
metric_names=['precision','recall','F1','foreground_IoU','crop_IoU']
def score(a):
 tp,fp,n,inter,union,oracle=a.T
 return 100*np.array([tp/np.maximum(1,tp+fp),tp/n,2*tp/(tp+fp+n),inter/np.maximum(1,union),oracle/n]).T
def measure(data):
 labels={};values={};res={}
 rng=np.random.default_rng(20423)
 for tag in data:
    obj=json.loads((root/(tag+'-'+sample+'.json')).read_text())
    a=np.array([[r.get(k,0)for k in ['tp','fp','n','inter','union','oracle']]for r in obj['rows']],float)
    labels[tag]=[r['key'] for r in obj['rows']]
    assert labels[tag]==labels['v7']
    if tag=='v7':idx=rng.integers(0,len(a),(5000,len(a)))
    res[tag]=score(a[idx].sum(1))
    v=values[tag]=score(a.sum(0))
    tp,fp,n=map(int,a.sum(0)[:3])
    w.writerow([sample,tag,len(a),n,tp,fp,n-tp,*v[:3].round(4),*(v[3:].round(4) if 'inter' in obj['rows'][0] else ['',''])])
 if sample=='shibuya':return
 pairs=[('v8','v7')]
 for candidate,base in pairs:
    d=values[candidate]-values[base]
    interval=np.percentile(res[candidate]-res[base],[2.5,97.5],axis=0)
    for j,k in enumerate(metric_names):
        if j>2 and base.startswith('pre'):continue
        out.writerow([sample,candidate,base,k,round(d[j],4),*interval[:,j].round(4)])
with open(root/'summary.csv','w') as f,open(root/'intervals.csv','w') as g:
 w=csv.writer(f);out=csv.writer(g)
 w.writerow(['sample','version','images','ground_truth','tp','fp','fn',*metric_names])
 out.writerow(['sample','variant','reference','metric','delta_pp','p025','p975'])
 for sample in ['check8','val8','penn','shibuya']:
    measure(['v7','v8']+(['strict'] if sample=='check8' else []))
