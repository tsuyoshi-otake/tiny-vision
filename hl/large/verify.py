"""Check the shipped image, machine instructions and framing. Requires GNU binutils."""
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
program = root / 'person'
elf = root / 'debug.elf'
image = program.read_bytes()
full = bytearray(elf.read_bytes())
assert image[:6] == b'\x7fELF\x02\x01' and len(image) <= 500000
assert int.from_bytes(image[18:20], 'little') == 62
assert struct.unpack_from('<Q', image, 32)[0] == 64
assert struct.unpack_from('<HH', image, 54) == (56, 3)
headers = [struct.unpack_from('<IIQQQQQQ',image,64+i*56) for i in range(3)]
assert [h[:2] for h in headers] == [(1,5),(1,6),(0x6474e551,6)]
assert headers[0][2] == 0 and headers[0][5] == len(image)
assert headers[1][5] == headers[2][5] == 0
full[40:48] = bytes(8)
full[58:64] = bytes(6)
assert image == full[:len(image)]
assert (root/'model.bin').read_bytes() in image
digest = hashlib.sha256(image).hexdigest()
assert digest == (root/'results/frozen.sha256').read_text().split()[0]

# Fail closed on any unreviewed instruction, including scalar and packed FP.
allowed = set("""
div jb jg jns js nop not setg vmovq vpabsw vpackusdw vpackuswb vpaddw vpand vpblendd
vpcmpgtw vpermd vphaddw vpmaxsw vpminsw vpminub vpmovzxbw vpmulld vpor vpshufb
vpsllw vpsraw vpsrld vpsrldq vpsrlw vpsubw vzeroupper

addl addq andl andq call dec idivl inc incl jbe movsbl movzwl pop ret setbe setne xchg
add and cltd cltq cmove cmovg cmovge cmovl cmovle cmovne cmovns cmovs cmp cmpb
cmpl idiv imul ja jae je jg jge jl jle jmp jne lea mov movb movl movq movslq
movzbl neg nopl nopw or push sar setae setl setle shl shr sub syscall test
vextracti128 vmovd vmovdqa vmovdqu vpaddd vpbroadcastd vphaddd vpmaddubsw
vpmaddwd vpmaxsd vpminsd vpsubd vpxor xor
""".split())
disassembly = subprocess.check_output(['objdump','-d','--no-show-raw-insn',elf], text=True)
ops = set()
for line in disassembly.splitlines():
    m = re.match(r'^\s*[\da-f]+:\s+(.*)', line)
    if not m:
        continue
    op = re.sub(r'^(?:data16 )?(?:cs )?', '', m[1]).split()[0]
    assert op in allowed, line
    ops.add(op)
assert {'syscall','vpmaddubsw','vpmaddwd'} <= ops
assert not subprocess.check_output(['nm','-u',elf]).strip()


def invoke(stream, status=0):
    p = subprocess.run([program],input=stream,stdout=subprocess.PIPE,timeout=10)
    assert p.returncode == status
    return p.stdout


def frame(w,h):
    return struct.pack('<II',w,h)


def one(message):
    output = invoke(message)
    n, = struct.unpack_from('<i', output)
    assert 0 <= n <= 256 and len(output) == 4+20*n
    scores = []
    for x,y,w,h,s in struct.iter_unpack('<5i', output[4:]):
        assert 0 <= x < x+w <= 640 and 0 <= y < y+h <= 640
        scores.append(s)
    assert sorted(scores,reverse=True) == scores
    return output


assert invoke(b'') == b''
for w,h in [(0,1),(1,0),(640,641),(641,640),(2**32-1,1)]:
    assert invoke(frame(w,h),2) == b''
for incomplete in [b'x',frame(1,1),frame(1,1)+b'xxx']:
    assert invoke(incomplete,1) == b''
tiny = frame(1,1)+bytes(4)
large = frame(640,640)+bytes(range(256))*6400
a,b = one(tiny),one(large)
assert a == bytes(4)
assert invoke(large+tiny+large) == b+a+b
opaque = bytearray(large)
opaque[11::4] = b'\xff'*(640*640)
assert one(opaque) == b
print(json.dumps(dict(sha256=digest, fileBytes=len(image), bssBytes=headers[1][6],
                      headersBytes=64+3*56, machineOps=sorted(ops), framing='passed',
                      dynamicLinker=False, externalSymbols=False),indent=2))
