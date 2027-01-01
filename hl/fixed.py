"""Obtain tiny-vision's two fixed COCO splits and verify every file."""
import argparse, csv, hashlib, subprocess, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlsplit

def fetch(row):
    path=urlsplit(row['url']).path
    filename=Path(path).name
    assert filename==f"{int(row['image_id']):012d}.jpg"
    dest=args.output/filename
    if dest.exists():
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==row['sha256'], str(dest)
        return 'cached'
    hosts=['https://s3.amazonaws.com/images.cocodataset.org', 'http://images.cocodataset.org','https://images.cocodataset.org']
    errors=[]
    for host in hosts+hosts[:2]:
        x=subprocess.run(['curl','-fsSL','--connect-timeout','8','--max-time','25','--max-filesize','8000000',host+path],capture_output=True)
        if not x.returncode and hashlib.sha256(x.stdout).hexdigest()==row['sha256']:
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(x.stdout)
            tmp.replace(dest)
            return host
        errors.append(x.stderr[:75].decode('utf8','replace').strip() or 'SHA256 differs')
    raise ValueError(str(errors))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',type=Path,default=Path('repo/corpus'))
    p.add_argument('--output',type=Path,default=Path('data'))
    p.add_argument('-j',type=int,default=20)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for split,n in [('val8',200),('check8',300)]:
        with (args.corpus/(split+'.csv')).open() as f:
            part=list(csv.DictReader(f))
            assert len(part)==n
            rows.extend(part)
    assert len({r['image_id'] for r in rows})==500
    start=time.monotonic()
    counts={}
    errors=0
    with ThreadPoolExecutor(args.j) as ex:
        pending={ex.submit(fetch,row):row for row in rows}
        for n,f in enumerate(as_completed(pending),1):
            r=pending[f]
            try:
                host=f.result()
                counts[host]=counts.get(host,0)+1
            except Exception as e:
                print('ERROR',r['image_id'],e,flush=True)
                errors+=1
            if n%20==0 or n==1: print(n,round(time.monotonic()-start,1),counts,errors,flush=True)
    sys.exit(bool(errors))
