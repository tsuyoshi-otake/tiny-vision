"""Pack the independently learned components and two operating parameters."""
import sys,hashlib
from pathlib import Path
from entropy7 import decode,encode
from decimal import Decimal
p=Path('person')
def make(path,head,threshold,strength,*mix):
 src=Path(path).read_bytes()
 assert encode(decode(src))==src
 u=bytearray(Path(head).read_bytes())
 assert len(u) in (240,360,420)
 u[-2:]=bytes([128+int(Decimal(threshold)*100),int(Decimal(strength)*100)])
 if mix:
  assert len(mix)==7 and len(u) in (240,360)
  u+=bytes(int(z) for z in mix)
 assert len(src)+len(u)<=2298
 print(len(src),len(u),len(src)+len(u)+772,hashlib.sha256(src+u).hexdigest())
 (p/'stage.bin').write_bytes(src)
 (p/'post.bin').write_bytes(u)
 (p/'detector.bin').write_bytes(src+u)
if __name__=='__main__':make(*sys.argv[1:])
