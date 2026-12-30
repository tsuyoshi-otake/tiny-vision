from pathlib import Path
import json,numpy as np
from PIL import Image, ImageDraw

def loaddev(path):
    pixels=[]
    for record in json.loads(Path(path).read_text()):
        p=np.asarray(Image.open(record['file']).convert("RGB"))
        H,W=p.shape[:2]
        for a in record['gt']:
            x=a['x']+a['w']/2-a['h']*.25
            y=a['y'];s=a['h']/64
            xx=np.clip(np.floor(x+(np.arange(32)+.5)*s).astype(int),0,W-1)
            yy=np.clip(np.floor(y+(np.arange(64)+.5)*s).astype(int),0,H-1)
            blank=Image.new("L",(W,H))
            draw=ImageDraw.Draw(blank)
            for poly in a["polys"]:
                draw.polygon([tuple(p) for p in np.rint(poly).astype(int).tolist()],fill=1)
            valid=np.asarray(blank)
            rgb=p[yy[:,None],xx]
            labels=valid[yy[:,None],xx]
            pixels.append(np.dstack((rgb,labels)).astype("u1"))
    return np.stack(pixels)
