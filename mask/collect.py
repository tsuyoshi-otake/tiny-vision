"""Replay the original train-only teacher batches without reading holdout images."""
from teacher_tiles import net,load,infer,out,pool
import numpy as np,json,hashlib,os,time
from pathlib import Path
def collect():
    label_data=json.loads((out/'coco.json').read_text())
    ref={(row['name'],a['id']):n for n,(row,a) in enumerate((row,a) for row in label_data for a in row['gt'])}
    crops=np.memmap(out/'coco.mask','u1','r').reshape(-1,64,32,4)
    assert len(crops)==len(ref)==4331
    # Only training scenes in teacher inference. The complete training list preserves
    # the identical 18-tile neighborhoods used before confidence filtering.
    stream=(row for i,row in enumerate(json.loads((pool/'set.json').read_text())) if i%10 and i%25!=1)
    logits=np.lib.format.open_memmap('scores.npy','w+',dtype='<f4',shape=(len(ref),64,32))
    seen=set();under=np.zeros(len(ref),'i')
    model=net()
    def process(tiles):
        if not any((a,g['id']) in ref for a,g,*_ in tiles):return
        straight=infer(model,tiles,False); flipped=infer(model,tiles,True)
        for (name,g,_,pix,truth),l,r in zip(tiles,straight,flipped):
            key=name,g['id']
            if key not in ref:continue
            k=ref[key]
            assert np.array_equal(crops[k,:,:,:3],pix),('misaligned',k)
            assert l is not None and r is not None
            z=.5*(l[0]+r[0])
            pred=(z+1.35*(2*truth.astype(float)-1))>0
            under[k]=np.sum(pred!=crops[k,:,:,3])
            logits[k]=z
            seen.add(k)
    start=time.time();tiles=[]
    for n,row in enumerate(stream):
        for item in load(row):
            tiles.append(item)
            if len(tiles)==18:process(tiles);tiles=[]
        if n%100==99:print('rows',n+1,'instances',len(seen),'dt',round(time.time()-start),flush=True)
    if tiles:process(tiles)
    logits.flush()
    print('labels aligned',len(seen),int(under.sum()),float(logits.mean()),float(logits.std()),flush=True)
    assert len(seen)==len(ref) and under.sum()==0
    Path('collected.json').write_text(json.dumps(dict(instances=len(seen),pixels=logits.size,different_pixels=int(under.sum()),mean_logit=float(logits.mean()),std_logit=float(logits.std()),teacher_sha256=hashlib.sha256((out/'u.onnx').read_bytes()).hexdigest(),raw_logit_sha256=hashlib.sha256(logits).hexdigest()),indent=2)+'\n')
if __name__=='__main__':collect()
