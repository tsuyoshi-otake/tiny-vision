"""Regenerate the gallery and optionally training inputs from the label archive.
No ONNX model is needed. Source photos and decoded frames are needed only for --rgb.
"""
import argparse, csv, base64, json, os
from pathlib import Path
import numpy as np

def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def get(path):
    return json.loads(path.read_text())

def put(path,data):
    path.write_text(json.dumps(data,separators=(',',':')))

def restore(root, rgb):
    d=Path(os.environ.get('TEACH','/tmp/teach'))
    pool=Path(os.environ.get('PEOPLE_ROOT','/tmp/peopledata'))
    records=[]
    if rgb:
        import cv2
        d.mkdir(exist_ok=True,parents=True)
        s=get(pool/'set.json')
        for subset,predicate in [('newtest',lambda i:i%10==0),('dev',lambda i:i%25==1)]:
            put(d/(subset+'.json'),[r for i,r in enumerate(s) if predicate(i)])
    for name,n in [('coco',4331),('mot',1403)]:
        byname={}
        rows=read(root/(name+'.csv'))
        bits=(root/(name+'.bits')).read_bytes()
        assert len(rows)==n and len(bits)==n*256
        for i,row in enumerate(rows):
            assert int(row['row'])==i
            encoded=base64.b64encode(bits[i*256:(i+1)*256]).decode('ascii')
            b={k:float(row[k]) if row[k] else None for k in ['x','y','w','h','conf','flip_iou','box_iou','polygon_iou']}
            b['id']=int(row['instance'])
            b['bits']=encoded
            byname.setdefault(row['image'],[]).append((i,b))
            records.append(dict(src=name,id=i,img=row['image'],c=b['flip_iou'],bits=encoded))
        if not rgb:continue
        src=([r for i,r in enumerate(s) if i%10 and i%25!=1] if name=='coco' else get(d/'mot_source.json'))
        lookup={r['name']:r for r in src}
        result=[]
        a=np.memmap(d/(name+'.mask'),mode='w+',dtype=np.uint8,shape=(n,64,32,4))
        a[:,:,:,3]=np.unpackbits(np.frombuffer(bits,np.uint8)).reshape(n,64,32)
        for key,entries in byname.items():
            row=lookup[key]
            image=cv2.imread(row['file'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:raise FileNotFoundError(row['file'])
            gt=[b for i,b in entries]
            keep={b['id'] for b in gt}
            ignore=list(row.get('ignore',[]))
            if name=='coco':
                ignore += [{k:b[k] for k in ('x','y','w','h')} for b in row['gt'] if b['id'] not in keep]
            for i,b in entries:
                h=b['h']
                xx=np.clip(np.floor(b['x']+b['w']/2+((np.arange(32)+.5)-16)*h/64).astype(int),0,image.shape[1]-1)
                yy=np.clip(np.floor(b['y']+(np.arange(64)+.5)*h/64).astype(int),0,image.shape[0]-1)
                a[i,:,:,:3]=image[yy[:,None],xx,::-1]
            result.append(dict(name=key,file=row['file'],gt=gt,ignore=ignore))
        a.flush()
        del a
        put(d/(name+'.json'),result)
        print(name,len(result),n)
    put(Path('demo/masks.json'),records)
    print('Gallery',len(records))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--rgb',action='store_true')
    args=ap.parse_args()
    restore(args.folder,args.rgb)
