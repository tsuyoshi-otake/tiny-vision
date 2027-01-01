"""Measure the frozen native detector on the 180 development photos."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from dev import iou

train = Path(sys.argv[1])
exe = Path(__file__).resolve().parent/'person'
labels = (train/'labels.json').read_bytes()
assert hashlib.sha256(labels).hexdigest() == 'ecd0dadda9a6a22f314706c2ca32345c0b29b3569e0be600bc62a08177231076'
rows = json.loads(labels)[::10]
with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
    tp = fp = ignored = people = small_tp = small_gt = 0
    for row in rows:
        with Image.open(train/'data'/f"{row['id']:012d}.jpg") as im:
            child.stdin.write(struct.pack('<II',*im.size))
            child.stdin.write(im.convert('RGBA').tobytes())
            child.stdin.flush()
        count, = struct.unpack('<i',child.stdout.read(4))
        assert 0 <= count <= 256
        left = row['gt'][:]
        people += len(left)
        small_gt += sum(b[3]<75 for b in left)
        for box in struct.iter_unpack('<5i',child.stdout.read(20*count)):
            q, idx = max([(iou(a,box),i) for i,a in enumerate(left)]+[(0,-1)])
            if q >= .5:
                small_tp += int(left.pop(idx)[3] < 75)
                tp += 1
            elif any(iou(a,box)>=.5 for a in row['ignore']):
                ignored += 1
            else:
                fp += 1
    child.stdin.close()
    assert child.wait() == 0
print(json.dumps(dict(images=len(rows),people=people,tp=tp,fp=fp,ignored=ignored,fn=people-tp,
                      f1=2*tp/(people+tp+fp), small_tp=small_tp,small_gt=small_gt,
                      executable=hashlib.sha256(exe.read_bytes()).hexdigest()),indent=2))
