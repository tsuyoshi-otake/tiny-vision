"""Recover train pixel coordinates, mix hard labels with teacher probabilities, refit the int64 residual."""
from pathlib import Path
from scipy.special import expit
import numpy as np, hashlib, json, os, sys, time
import train,fit3
from dev import loaddev
root=Path(__file__).resolve().parent
teacher=Path(os.getenv('TEACH','/tmp/teach'))

def examples():
    s=json.loads((root/'collected.json').read_text())
    assert s['different_pixels']==0 and s['instances']==4331
    a=np.load(root/'sample.npz'); x,y=a['x'],a['y']
    logits=np.load(root/'scores.npy',mmap_mode='r')
    assert hashlib.sha256(logits).hexdigest()==s['raw_logit_sha256']
    hard=train.corpus('coco',teacher)
    count=len(hard); per=round(85000/count)
    old=len(x)-count*per
    assert old==389*round(85000/389)
    # The v3 sampler restarts its offset every 256 examples.
    i=np.arange(count)[:,None]
    j=(((i%256)+1)*1369+np.arange(per)*(2048//per))%2048
    assert np.array_equal(hard[i,j//32,j%32,3].ravel(),y[old:])
    z=np.array(logits[i,j//32,j%32].ravel(),dtype='f')
    assert np.isfinite(z).all()
    return x,y,z

def mix(y,z,alpha,temp):
    labels=y.copy()
    labels[-len(z):]=(1-alpha)*y[-len(z):]+alpha*expit(z/temp)
    return labels

def candidate(x,labels,epochs=64,seed=42):
    for epoch,w,_ in fit3.learned(x,labels,epochs,seed):
        if epoch==epochs:
            result=fit3.pack(x,labels,w)
            assert len(result)==496 and result[:66]==fit3.b
            return result
    raise ValueError('No checkpoint')
def evaluate(raw,val,coco):
    a=train.metrics(val,raw); b=train.metrics(coco,raw)
    return dict(penn_val=a,coco_dev=b,mean=(a['iou']+b['iou'])/2)

if __name__=='__main__':
    x,y,z=examples()
    val=train.load('val');coco=loaddev(teacher/'dev.json')
    print('sample logit statistics',len(x),len(z),np.percentile(z,[1,10,25,50,75,90,99]),flush=True)
    print('mean untempered uncertainty',np.mean(np.minimum(expit(z),expit(-z))),flush=True)
    for setting in sys.argv[1:] or ['50,1','25,1','75,1','50,2']:
        alpha,temp=map(float,setting.split(','))
        name='d%dt%g'%(alpha,temp)
        t=time.time(); labels=mix(y,z,alpha*.01,temp)
        model=candidate(x,labels)
        (root/(name+'.bin')).write_bytes(model)
        metrics=evaluate(model,val,coco)
        metrics.update(alpha=alpha*.01,temperature=temp,epochs=64,pixel_targets=len(z),delta=float(np.abs(labels-y).sum()/len(z)))
        (root/(name+'.json')).write_text(json.dumps(metrics,indent=2)+'\n')
        print(name,metrics['penn_val']['iou'],metrics['coco_dev']['iou'],metrics['mean'],round(time.time()-t,2),flush=True)
