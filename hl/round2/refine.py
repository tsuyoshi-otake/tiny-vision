"""Recheck finalists on the 180 development photos without the search cache limit."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from emit import emit

ap=argparse.ArgumentParser()
ap.add_argument('train',type=Path)
ap.add_argument('run',type=Path)
ap.add_argument('--jobs',type=int,default=4)
a=ap.parse_args()
here=Path(__file__).resolve().parent
run=a.run.resolve()
base=json.loads((run/'config.json').read_text())
env=dict(os.environ,PYTHONPATH=str(here.parent),OPENBLAS_NUM_THREADS='1')
shutil.copyfile(here.parent/'hl.ld',run/'hl.ld')
schedules=[(188,0),(166,215),(155,188),(166,205),(176,222),(186,225),(160,200),(180,0)]
def check(schedule):
    first,fine=schedule
    cfg=dict(base,FIRST=first,FINE=fine)
    work=run/f'scale-{first}-{fine}'
    work.mkdir(exist_ok=True)
    for f in ['detect.c','hog.h','pyramid.h','rules.h','build.sh','check_dev.py']:
        shutil.copyfile(here/f,work/f)
    emit(run,cfg,work)
    b=subprocess.run(['sh','build.sh'],cwd=work,capture_output=True,text=True)
    if b.returncode:
        if 'AssertionError:' not in b.stderr:raise RuntimeError(b.stderr)
        return dict(first=first,fine=fine,too_large=b.stderr.strip().split()[-1])
    r=json.loads(subprocess.check_output([sys.executable,'-B',work/'check_dev.py',a.train],env=env))
    r.update(first=first,fine=fine,size=(work/'person').stat().st_size)
    print(r,flush=True)
    return r
with ThreadPoolExecutor(a.jobs) as pool:
    runs=list(pool.map(check,schedules))
(run/'scales.json').write_text(json.dumps(runs,indent=2)+'\n')
