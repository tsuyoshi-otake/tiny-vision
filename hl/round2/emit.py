"""Write the inference-only constants. No external model file at runtime."""
import json,sys
from pathlib import Path
import numpy as np

def emit(run,cfg,out):
    flags=['FIRST','NEXT','GATE','EARLY','REJECT','NT','GAIN','BIAS','SMALL','CUTOFF','NMS']
    (out/'config.h').write_text(''.join(f'#define {k} ({cfg[k]})\n' for k in flags))
    w=np.fromfile(run/'selected',np.int8).reshape(16,8,16)
    assert np.array_equal(w,w[:,::-1,np.r_[(-np.arange(8))%8,8:16]])
    assert abs(w.astype(np.int32)).max()<=31
    x=w[:,:4,:].ravel()
    bits=sum((int(v)&63)<<(6*i) for i,v in enumerate(x))
    buf=bits.to_bytes(768,'little')
    lines=['static const byte __attribute__((aligned(1))) packed[769]={']
    for j in range(0,768,16):
        lines.append('    '+','.join(map(str,buf[j:j+16]))+',')
    lines.append('};')
    trees=np.load(run/f"trees{cfg['set']}.npy")[:cfg['NT']]
    assert len(trees)==cfg['NT']
    shape=np.load(run/'shape.npy')[cfg['shape']]
    ids={int(t[k])+256*int(t[k+1]) for t in list(trees)+[shape] for k in (0,3,6)}
    with (out/'config.h').open('a') as f:
        print('#define USED',sum(1<<k for k in ids if k<12),file=f)
        print('#define FINE',cfg.get('FINE',0),file=f)
    def render(t):
        b=t.tobytes()
        i=t.view('i1')
        tests=["{%d,%d}"%(int.from_bytes(b[z:z+2],'little'),i[z+2]) for z in [0,3,6]]
        return '{{'+','.join(tests)+'},{'+','.join(map(str,i[9:]))+'}}'
    lines.append('static const Tree shape='+render(shape)+';')
    lines.append('static const s8 grow[]={'+','.join(map(str,cfg['grow']))+'};')
    lines.append('static const s8 trim[]={'+','.join(map(str,cfg['trim']))+'};')
    lines.append('static const Tree __attribute__((aligned(1))) trees[NT]={')
    lines.extend('    '+render(t)+',' for t in trees)
    lines.append('};')
    (out/'model.h').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    work=Path(sys.argv[1])
    if sys.argv[2]=='best':
        cfg=json.loads((work/'config.json').read_text())
        scales=json.loads((work/'scales.json').read_text())
        # Maximize exact micro F1 without floating point.
        best=None
        for x in scales:
            if 'too_large' in x:continue
            if best is None or x['tp']*(best['people']+best['fp'])>best['tp']*(x['people']+x['fp']):
                best=x
        if best is None:raise ValueError('No build fits the byte budget')
        cfg.update(FIRST=best['first'],FINE=best['fine'])
        (work/'selected.json').write_text(json.dumps(cfg,indent=2)+'\n')
    else:
        cfg=json.load(open(sys.argv[2]))
    emit(work,cfg,Path(sys.argv[3]) if len(sys.argv)>3 else Path(__file__).resolve().parent)
