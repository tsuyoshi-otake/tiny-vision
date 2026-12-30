"""Build exclusion fingerprints for all existing splits; no inference."""
from pathlib import Path
import os,json,csv
from check7 import previous,digest,sha
from check6 import slim_rows
from split import ROOT
import split
BASE=Path(split.__file__).resolve().parent
SRC=Path(__file__).resolve().parent
def previous8():
    before,ids,paths,ann=previous(ROOT,BASE/'train7nc.csv')
    for tag,n in [('check7',300),('bgtest7',150)]:
        ids[tag]=[]
        for row in slim_rows(tag):
            i=row['id'];assert i not in paths
            ids[tag].append(i)
            paths[i]=(Path(row['file']),row['sha256'])
            for g in row['gt']:
                assert g['id']not in ann
                ann.add(g['id'])
        assert len(ids[tag])==n
        with (BASE/(tag+'.csv')).open()as f:
            assert [(int(r['image_id']),r['sha256'])for r in csv.DictReader(f)]==[(i,paths[i][1])for i in ids[tag]]
    assert len(paths)==10220
    return before,ids,paths,ann
def index(paths):
    files={};pixels={}
    for i,(p,expected) in paths.items():
        if expected is None and not p.is_file():continue
        a,b=digest(p)
        assert expected is None or expected==a
        assert a not in files and b not in pixels
        files[a]=i;pixels[b]=i
    return files,pixels
if __name__=='__main__':
    _,_,paths,ann=previous8()
    print('prior',len(paths),len(ann),flush=True)
    old=index(paths)
    out=SRC/'old.tmp'
    out.write_text(json.dumps(old))
    out.rename(SRC/'old.json.tmp')
    print('prior fingerprints',len(old[0]),flush=True)
