"""Measure mean person-mask IoU for each validation set, never the holdout."""
import json,sys,os,train
from dev import loaddev
from pathlib import Path
if __name__=='__main__':
    src=Path(os.getenv('TEACH','/tmp/teach'))
    val=train.load('val')
    external=loaddev(src/'dev.json')
    output={}
    for file in (sys.argv[1:] or ['v3.bin','hard.bin','mask.bin']):
        raw=Path(file).read_bytes()
        p=train.metrics(val,raw)
        d=train.metrics(external,raw)
        output[Path(file).name]=dict(bytes=len(raw),penn_val=p,coco_dev=d,mean=(p['iou']+d['iou'])/2)
    print(json.dumps(output,indent=2))
