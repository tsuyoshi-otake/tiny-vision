"""Repeat the chosen distillation and matched hard-label control. No heldout evaluation."""
from pathlib import Path
from distill import examples, mix
from refine import refine
import hashlib
root=Path(__file__).resolve().parent
if __name__=='__main__':
    x,y,z=examples()
    original=(root/'v3.bin').read_bytes()
    assert len(original)==496
    for name,alpha in [('hard',0.0),('mask',.25)]:
        b=refine(original,x,mix(y,z,alpha,1.),rounds=2)
        assert len(b)==496 and b[:66]==original[:66]
        out=root/('replay-'+name+'.bin')
        out.write_bytes(b)
        print(name,hashlib.sha256(b).hexdigest(),'identical',b==(root/(name+'.bin')).read_bytes(),flush=True)
