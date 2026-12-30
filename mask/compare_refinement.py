"""Train-only ablations of V3 discrete seed updates, with development-only comparison."""
from refine import *
if __name__=='__main__':
    x,y,z=examples()
    val=train.load('val');ext=loaddev(teacher/'dev.json')
    params=[(0,1),(25,1),(50,1),(75,1),(50,2),(25,2),(50,.5),(100,1)]
    b=(root/'v3.bin').read_bytes()
    for a,t in params:
        alpha=a*.01;name='r%dt%g'%(a,t)
        labels=mix(y,z,alpha,t)
        model=refine(b,x,labels)
        output=evaluate(model,val,ext)
        output.update(initial='v3',alpha=alpha,temperature=t,pixel_targets=len(z),rounds=2)
        (root/(name+'.bin')).write_bytes(model)
        (root/(name+'.json')).write_text(json.dumps(output,indent=2)+'\n')
        print(name,output['penn_val']['iou'],output['coco_dev']['iou'],output['mean'],flush=True)
