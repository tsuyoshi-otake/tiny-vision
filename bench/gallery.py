"""Optional, local-only: cache YOLO overlays for the chosen gallery for the sample HTML."""
from pathlib import Path
import base64,hashlib,json,subprocess,sys
import yolo11
import numpy as np
model = Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/t8/yolo/yolo11n-seg.onnx')
assert yolo11.model_info(model)['sha256']=='f2616a376c3999dfecad4e1e4488c7a2729edf1c74081e74fdc9bdff4a1d6547'
run = yolo11.session(model)
data = {}
decode = """require('sharp')(process.argv[1]).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true}).then(({data,info})=>{
  const head=Buffer.alloc(8);head.writeUInt32LE(info.width);head.writeUInt32LE(info.height,4)
  process.stdout.write(Buffer.concat([head,data]))
})"""
public = "--pages" in sys.argv
for key in (["qfront","station","rain"] if public else ['street','331','339','528','1221','1416','652','1000']):
    path = Path("samples",key+".webp") if public else Path('street.webp' if key=='street' else 'scenes/'+key+'.webp')
    raw = subprocess.check_output(['node','-e',decode,str(path)])
    w,h = (int(z) for z in np.frombuffer(raw,'<u4',2))
    img = np.frombuffer(raw,'u1',offset=8).reshape(h,w,4)
    boxes,mask = yolo11.predict(run,img)
    # Lengths of alternating background and foreground runs, starting with background.
    boundaries=np.flatnonzero(np.diff(np.r_[np.uint8(0),mask.ravel()]))
    lengths=np.diff(np.r_[0,boundaries,mask.size])
    assert np.array_equal(np.repeat(np.arange(len(lengths))%2,lengths),mask.ravel())
    packed = bytearray()
    for length in lengths.tolist():
        while length>=128:
            packed.append(128|(length&127))
            length>>=7
        packed.append(length)
    data[key] = dict(width=w,height=h,source=hashlib.sha256(path.read_bytes()).hexdigest(),
                     boxes=boxes,mask=base64.b64encode(packed).decode(),pixels=int(mask.sum()))
    print(key,len(boxes),int(mask.sum()),len(packed))
Path("samples" if public else "scenes","yolo.json").write_text(json.dumps(data,separators=(',',':')))
