"""Pack the chosen tree prefixes and four bounding box regressors into one image."""
import sys,json
from pathlib import Path
def emit(run,cfg,out):
    ns=[96*cfg['R'+str(i)] for i in range(4)]
    data=(run/'selected').read_bytes()
    assert len(data)==2048 and max(abs(int.from_bytes([i],signed=True)) for i in data)<=31
    for i,n in enumerate(ns):
        data+=(run/f'forest{i}').read_bytes()[:253*n]
    if cfg['MIX']:
        for i in range(4):
            data+=(run/f'edge{i}').read_bytes()
    total=sum(ns)+(288 if cfg['MIX'] else 0)
    assert len(data)==2048+total*253
    (out/'model.bin').write_bytes(data)
    constants={k:cfg[k] for k in 'FIRST FINE GATE EARLY PROBE PRIOR SMALL NMS MIX WIDEN TRIM TOP BIAS CUTOFF'.split()}
    if 'AGREE' in cfg:
        constants.update({k:cfg[k] for k in ('AGREE','BONUS','BLEND','FINAL')})
    constants.update(NEXT=255,USED=4095,MODELS=sum(n>0 for n in ns),NT=sum(ns),TOTAL=total)
    (out/'config.h').write_text(''.join(f'#define {k} ({v})\n' for k,v in constants.items()))
if __name__=='__main__':
    emit(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()),Path(sys.argv[3]))
