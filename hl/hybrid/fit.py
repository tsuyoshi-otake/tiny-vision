"""Train on train2017, choose the operating point on its 1-in-10 dev split."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dev import iou

def matrix(a,b):
    if not len(b):return np.zeros((len(a),0))
    b=np.array(b)[:,:4]
    z=np.maximum(0,np.minimum(a[:,None,:2]+a[:,None,2:],b[:,:2]+b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2)
    return z/(a[:,2:].prod(1)[:,None]+b[:,2:].prod(1)-z)

def inputs(folder,labels,augment):
    for i,g in enumerate(labels):
        yield folder,g,i%10==0
    if augment:
        for i,g in enumerate(labels):
            if i%10:
                h=g.copy()
                for k in ['gt','ignore']:
                    h[k]=[[g['width']-x-w,y,w,d] for x,y,w,d in g[k]]
                yield folder.with_name(folder.name+'-flip'),h,False

def dataset(folder,labels,augment):
    rows=[]; dev=[]; target=[]; delta=[]; mix=[]; bounds=[]
    for src,g,held in inputs(folder,labels,augment):
        rec=json.loads((src/f"{g['id']:012d}.json").read_bytes())
        assert rec['id']==g['id']
        v=rec['rows']
        a=np.array([b['box'] for b in v],float).reshape(-1,4)
        if held:dev.append((g,slice(len(rows),len(rows)+len(v))))
        if not len(v):continue
        rows+=v
        bounds+=[[g['width'],g['height']]]*len(v)
        for b in v:mix.append(np.mean([q for q in b['peers'] if q],axis=0))
        z=matrix(a,g['gt'])
        ov=z.max(axis=1,initial=0)
        skip=matrix(a,g['ignore']).max(axis=1,initial=0)>=.5
        t=np.where(ov>=.5,1,np.where(skip,-1,0))
        target.extend(t if not held else [-1]*len(v))
        best=np.array(g['gt'])[z.argmax(axis=1)] if len(g['gt']) else a
        delta.extend((best[:,:4]-a)/a[:,[2,3,2,3]])
    x=np.array([b['feats'] for b in rows])
    a=np.array([b['box'] for b in rows])
    return x,a,np.array(mix),np.array(bounds),np.array(delta),np.array(target),dev

def pack(t):
    return [[round(float(n['value']),9)] if n['is_leaf'] else
        [int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right'])] for n in t.nodes]
def linear(x,y,coef):
    sd=x.std(0).clip(.03)
    model=coef.fit(x/sd,y)
    return np.column_stack([np.atleast_2d(model.coef_)/sd,np.atleast_1d(model.intercept_)]).round(9)

def curve(dev,boxes,scores,overlap):
    tp=[]; fp=[]; count=0
    cuts=np.arange(-2.4,.81,.1).round(2)
    for g,s in dev:
        count+=len(g['gt'])
        left=g['gt'][:];seen=[]
        for j in (-scores[s]).argsort(kind='stable'):
            score=scores[s][j]
            if score<cuts[0]:break
            b=boxes[s][j]
            if any(iou(b,e)>=overlap for e in seen):continue
            seen.append(b)
            u,k=max([(iou(b,e),k) for k,e in enumerate(left)]+[(0,-1)])
            if u>=.5:tp.append(score);left.pop(k)
            elif not any(iou(b,e)>=.5 for e in g['ignore']):fp.append(score)
    t=(np.array(tp)[:,None]>=cuts).sum(0)
    f=(np.array(fp)[:,None]>=cuts).sum(0)
    f1=2*t/(count+t+f)
    # Prefer a stable cutoff. Average across the three neighbouring thresholds.
    smoothed=np.convolve(f1,[.25,.5,.25],mode='same')
    i=smoothed.argmax()
    return dict(cut=float(cuts[i]),smooth=float(smoothed[i]),f1=float(f1[i]),tp=int(t[i]),fp=int(f[i]),fn=int(count-t[i]))

def train(folder,labels,augment):
    x,a,mix,bounds,delta,t,dev=dataset(folder,labels,augment)
    assert np.isfinite(x).all() and len(dev)==180
    print(folder,len(x),'rows, train',np.bincount(t[t>=0]),flush=True)
    fit=t>=0;reg=t==1
    corr=linear(x[reg],delta[reg],Ridge(alpha=600))
    x1=np.column_stack([x,np.ones(len(x))])
    adjustment=(x1@corr.T).clip(-.21,.21)*a[:,[2,3,2,3]]
    candidates=[]
    for kind in ['logistic','trees','blend']:
        if kind=='logistic':
            coeff=linear(x[fit],t[fit],LogisticRegression(C=.025,max_iter=900))[0]
            logit=x1@coeff
            scores=logit
        elif kind=='trees':
            tree=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=8,learning_rate=.09,
                l2_regularization=6,min_samples_leaf=45,random_state=5,early_stopping=False).fit(x[fit],t[fit])
            boosted=tree.decision_function(x)
            scores=boosted
        else:scores=.5*(logit+boosted)
        for blend,offset,expand in [(0,0,0),(.65,0,.04),(.4,1,0),(.4,1,.07),(.4,0,.10)]:
            b=a+(mix-a)*blend+adjustment*offset
            b[:,:2]-=b[:,2:]*[expand,.018]
            b[:,2:]*=[1+expand*2,1.036]
            end=np.minimum(b[:,:2]+b[:,2:],bounds)
            b[:,:2]=np.maximum(0,b[:,:2]);b[:,2:]=end-b[:,:2]
            for nms in [.32,.44]:
                candidates.append(dict(kind=kind,blend=blend,offset=offset,expand=expand,nms=nms,**curve(dev,b,scores,nms)))
    chosen=max(candidates,key=lambda r:r['smooth'])
    model={k:chosen[k] for k in ['kind','blend','offset','expand','nms','cut']}
    if chosen['offset']:model['corr']=corr.tolist()
    if chosen['kind']!='trees':model['coeff']=coeff.tolist()
    if chosen['kind']!='logistic':
        model['base']=float(tree._baseline_prediction[0,0])
        model['trees']=[pack(t[0]) for t in tree._predictors]
    print(folder.name,chosen,flush=True)
    return model,dict(best=chosen,trials=candidates)

if __name__=='__main__':
    source,folder,dest=map(Path,sys.argv[1:4])
    data=(source/'labels.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
    labels=json.loads(data)
    assert len(labels)==1800
    for key in sys.argv[4:] or ('local','rescue','hybrid','coarse','local-aug','rescue-aug','hybrid-aug','coarse-aug'):
        m,summary=train(folder/key.removesuffix('-aug'),labels,key.endswith('-aug'))
        (dest/(key+'.model')).write_text(json.dumps(m,separators=(',',':'))+'\n')
        (dest/(key+'.dev')).write_text(json.dumps(summary,indent=2)+'\n')
