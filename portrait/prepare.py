"""Recreate the train / development / test split from the two source mirrors."""
from pathlib import Path
import csv, argparse, hashlib, re

def select(src, filenames):
    state=20261230
    def shuffle(rows):
        nonlocal state
        for i in range(len(rows),1,-1):
            state=(1664525*state+1013904223)&0xffffffff
            j=state%i
            rows[j],rows[i-1]=rows[i-1],rows[j]
        return rows
    groups={}
    for row in csv.DictReader(src):
        key=Path(row['file']).name
        if key not in filenames or not re.match(r'^[2-6]0-',row['age']):continue
        bucket=(row['gender'],row['race'])
        groups.setdefault(bucket,[[] for _ in range(5)])[int(row['age'][0])-2].append((key,row['gender']))
    assert len(groups)==14
    folds=[[] for _ in range(5)]
    for ages in groups.values():
        for n,rows in zip([4,3,2,2,1],ages):
            shuffle(rows)
            for k in range(5):folds[k].extend(rows[k*n:(k+1)*n])
    out=[row for fold in folds for row in shuffle(fold)]
    assert len(out)==840
    return 'file,label\n'+''.join(f'{file},{label}\n' for file,label in out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('images',type=Path,help='checkout of vaishnavejp/FairFace-Dataset')
    p.add_argument('annotations',type=Path,help='data/fairface_label_train.csv')
    args=p.parse_args()
    filenames={f.name for f in args.images.glob('*.jpg')}
    with args.annotations.open(encoding='utf-8-sig') as csvfile:
        labels=select(csvfile,filenames).encode('utf8')
    digest=hashlib.sha256(labels).hexdigest()
    assert digest=='1f8f73158b7bba5f94b4729d9075b4f51da26c2c066a8ea9ed0b3aa01bd90fcf',digest
    target=args.images/'labels.csv'
    if target.exists() and target.read_bytes()!=labels:raise FileExistsError(target)
    target.write_bytes(labels)
    print(digest,target)
