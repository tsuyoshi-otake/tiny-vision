from pathlib import Path
import sys,struct
folder=Path(sys.argv[1])
a=Path('experiments/pair/patch2.bin').read_bytes()
b=Path('experiments/research/patch2.bin').read_bytes()
header=bytearray(a[:120]+b[:120])
for i in range(58,240,60):
 struct.pack_into('<e',header,i,.5*struct.unpack_from('<e',header,i)[0])
(folder/'post.bin').write_bytes(header)
