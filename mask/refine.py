"""Refine packed integer hidden units directly on soft training targets."""
from distill import *
from scipy.optimize import minimize_scalar
book=fit3.book

def unpack(b):
    raw=np.frombuffer(b,'u1')
    seeds=raw[66:474].reshape(12,34).copy()
    scales=raw[474:486].copy()
    out=raw[486:492].copy()
    k=np.frombuffer(b[492:],'<f4')[0]/50
    return seeds,scales,out,k

def refine(raw,x,y,rounds=2):
    seeds,scales,out,k=unpack(raw)
    x=x.astype('f'); y=y.astype(float)
    base=x@fit3.base
    codes=book[seeds].reshape(12,68)/scales[:,None]
    coef=book[out].ravel()*k
    h=np.tanh(x@codes.T)
    z=base+h@coef
    def loss(v):return np.logaddexp(v,0).sum()-y@v
    current=loss(z)
    for n in range(rounds):
        for j in (range(12) if n%2==0 else reversed(range(12))):
            # Gauss-Newton curvature for this hidden unit and seed.
            dz=(1-h[:,j]**2)*coef[j]
            score=expit(z)
            g=x.T@((score-y)*dz).astype('f')
            curv=(score*(1-score)*dz**2).astype('f')
            H=(x.T*curv)@x + np.eye(68)*2
            trial=None
            for step in (0,-1,1,-2,2):
                r=int(scales[j])+step
                if r<=0:continue
                candidate=seeds[j].copy()
                vals=book/r
                diff=vals[candidate].ravel()-codes[j]
                for _ in range(2):
                    for l in range(34):
                        sl=slice(2*l,2*l+2)
                        d=vals-vals[candidate[l]]
                        risk=d@(g[sl]+H[sl]@diff)+.55*(d@H[sl,sl]*d).sum(1)
                        best=risk.argmin()
                        diff[sl]+=d[best]
                        candidate[l]=best
                cost=diff@g+.55*(diff@H@diff)
                if trial is None or cost<trial[0]:trial=cost,candidate,r,diff
            cost,candidate,r,diff=trial
            hh=np.tanh(x@(codes[j]+diff).astype('f'))
            zz=z+(hh-h[:,j])*coef[j]
            new=loss(zz)
            if new<current:
                current=new
                seeds[j]=candidate;scales[j]=r;z=zz;h[:,j]=hh;codes[j]+=diff
        # Refit the last integer layer using soft labels and the same 6 bytes for 12 output weights.
        def obj(c):
            t=base+h@c
            return loss(t)+4*c@c,h.T@(expit(t)-y)+8*c
        c=fit3.minimize(obj,coef,jac=True,method='L-BFGS-B').x
        score=expit(base+h@c);H=(h.T*(score*(1-score)))@h+np.eye(12)*8
        best=None
        for v in np.linspace(.55,1.4,80)*63/np.max(abs(c)):
            vals=book/v
            idx=train.pack(c*v,2)
            diff=vals[idx].ravel()-c
            for _ in range(3):
                for j in range(6):
                    sl=slice(2*j,2*j+2);ds=vals-vals[idx[j]]
                    risk=ds@(2*H[sl]@diff)+(ds@H[sl,sl]*ds).sum(-1)
                    pick=risk.argmin()
                    diff[sl]+=ds[pick]
                    idx[j]=pick
            val=diff@H@diff
            if best is None or best[0]>val:best=val,idx,v
        cand=book[best[1]].ravel()/best[2]
        zz=base+h@cand
        new=loss(zz)
        if new<current:
            current=new
            out=best[1];k=1/best[2];coef=cand;z=zz
        result=raw[:66]+seeds.tobytes()+scales.tobytes()+out.tobytes()+np.float32(50*k).tobytes()
        assert len(result)==496
        print('sweep',n+1,current,flush=True)
    return result

if __name__=='__main__':
    x,y,z=examples()
    val=train.load('val');ext=loaddev(teacher/'dev.json')
    for base_name in sys.argv[1:]:
        name='q'+base_name
        b=(root/(base_name+'.bin')).read_bytes()
        if base_name=='v3':alpha=.5;temp=1
        else:
            details=json.loads((root/(base_name+'.json')).read_text())
            alpha=details['alpha'];temp=details['temperature']
        t=time.time()
        labels=mix(y,z,alpha,temp)
        m=refine(b,x,labels)
        (root/(name+'.bin')).write_bytes(m)
        stats=evaluate(m,val,ext)
        stats.update(initial=base_name,alpha=alpha,temperature=temp,pixel_targets=len(z),rounds=2)
        (root/(name+'.json')).write_text(json.dumps(stats,indent=2)+'\n')
        print(name,stats['penn_val']['iou'],stats['coco_dev']['iou'],stats['mean'],round(time.time()-t,2),flush=True)
