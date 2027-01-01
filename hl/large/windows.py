"""Collect ranked windows from three development finalists, before NMS."""
import hashlib,json,struct,subprocess,shutil,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from export import emit
root,run=map(Path,sys.argv[1:3])
run=run.resolve()
buf=(root/'labels.json').read_bytes()
assert hashlib.sha256(buf).hexdigest()=='ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
labels=json.loads(buf)[::10]
refined=json.load(open(run/'refine.json'))
valid=sorted([r for r in refined if 'config' in r],key=lambda x:-x['f1ppm'])
choices=[valid[0]]
for test in [lambda x: x['scanBytes']>450000,lambda x: x['scanBytes']<300000]:
    r=next((x for x in valid if test(x)),None)
    if r and r not in choices:choices.append(r)
frames=[]
for g in labels:
    with Image.open(root/'data'/f"{g['id']:012d}.jpg") as im:
        frames.append(struct.pack('<II',*im.size)+im.convert('RGBA').tobytes())
def evaluate(row):
    i=row['index']
    d=run/f'raw-{i}'
    d.mkdir(exist_ok=True)
    for f in ['detect.c','forest.h','build.sh']:
        shutil.copyfile(run/f'try-{i}'/f,d/f)
    emit(run,dict(row['config'],CUTOFF=-85000,NMS=101),d)
    subprocess.run(['sh','build.sh'],cwd=d,check=True,stdout=subprocess.DEVNULL)
    with subprocess.Popen([d/'person'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc,(d/'boxes').open('wb') as out:
        for frame in frames:
            proc.stdin.write(frame)
            proc.stdin.flush()
            header=proc.stdout.read(4)
            n,=struct.unpack('<i',header)
            assert 0<=n<=256
            out.write(header+proc.stdout.read(n*20))
        proc.stdin.close()
        assert proc.wait()==0
    print(i,row['scanBytes'],(d/'boxes').stat().st_size,flush=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(evaluate,choices))
(run/'finalists.json').write_text(json.dumps(choices,indent=2)+'\n')
