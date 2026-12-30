"""Increase the sampling density over the same 4,331 teacher examples."""
from refine import *
def observations(count=40):
    raw=train.corpus('coco',teacher)
    X,y=train.train_features(raw,fit3.b[:32],len(raw)*count)
    i=np.arange(len(raw))[:,None]
    j=(((i%256)+1)*1369+np.arange(count)*(2048//count))%2048
    assert np.array_equal(raw[i,j//32,j%32,3].ravel(),y)
    logits=np.load(root/'scores.npy',mmap_mode='r')
    z=np.array(logits[i,j//32,j%32].ravel(),dtype='f')
    original=np.load(root/'sample.npz')
    old=389*round(85000/389)
    return np.vstack([original['x'][:old],X]),np.r_[original['y'][:old],y],z
if __name__=='__main__':
    count=40
    if not (root/'extended.npz').exists():
        x,y,z=observations(count)
        np.savez(root/'extended.npz',x=x,y=y,z=z)
    else:
        data=np.load(root/'extended.npz')
        x,y,z=data['x'],data['y'],data['z']
    print('more',x.shape,y.shape,z.shape,flush=True)
    val=train.load('val');ext=loaddev(teacher/'dev.json')
    b=(root/'v3.bin').read_bytes()
    for a,t in [(0,1),(25,1),(50,1)]:
        alpha=a*.01;name='m%dt%g'%(a,t)
        labels=mix(y,z,alpha,t)
        model=refine(b,x,labels)
        output=evaluate(model,val,ext)
        output.update(initial='v3',alpha=alpha,temperature=t,pixel_targets=len(z),rounds=2)
        (root/(name+'.bin')).write_bytes(model)
        (root/(name+'.json')).write_text(json.dumps(output,indent=2)+'\n')
        print(name,output['penn_val']['iou'],output['coco_dev']['iou'],output['mean'],flush=True)
