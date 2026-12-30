"""Build a 4-cell x 16-output f32x4 microkernel. Inputs, biases and filters live in the caller's linear memory."""
from pathlib import Path
import subprocess,sys,base64
wat=['''(module
 (memory (export "memory") 1)
 (func (export "line") (param $src i32) (param $dst i32) (param $end i32)
       (param $weights i32) (param $bias i32) (param $stride i32) (param $row i32) (param $window i32)
       (local $p i32) (local $x i32) (local $w i32) (local $l i32)
       (local $a v128) (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)''']
add=wat.append
def cells():
 for i in range(4):
  for j in range(4):yield i,j,f'$z{i}_{j}'
for i,j,z in cells():add(f'(local {z} v128)')
add('(loop $col')
for i,j,z in cells():add(f'(local.set {z} (v128.load offset={j*16} (local.get $bias)))')
add('''(local.set $w (local.get $weights))
 (local.set $p (local.get $src))
 (local.set $l (i32.const 3))
 (loop $kh
 (local.set $x (local.get $p))
 (loop $kw''')
for j in range(4):add(f'(local.set $v{j} (v128.load offset={16*j} (local.get $w)))')
for i,j,z in cells():
 if j==0:add(f'(local.set $a (v128.load32_splat (i32.add (local.get $x) (i32.mul (local.get $stride) (i32.const {i})))))')
 add(f'(local.set {z} (f32x4.add (local.get {z}) (f32x4.mul (local.get $a) (local.get $v{j}))))')
add('''(local.set $w (i32.add (local.get $w) (i32.const 64)))
 (local.set $x (i32.add (local.get $x) (i32.const 4)))
 (br_if $kw (i32.lt_u (local.get $x) (i32.add (local.get $p) (i32.mul (local.get $stride) (local.get $window))))))
 (local.set $p (i32.add (local.get $p) (local.get $row)))
 (br_if $kh (local.tee $l (i32.sub (local.get $l) (i32.const 1)))))''')
for i,j,z in cells():add(f'(v128.store offset={i*64+j*16} (local.get $dst) (local.get {z}))')
add('''(local.set $src (i32.add (local.get $src) (i32.mul (local.get $stride) (i32.const 4))))
 (local.set $dst (i32.add (local.get $dst) (i32.const 256)))
 (br_if $col (i32.lt_u (local.get $dst) (local.get $end))))))''')
p=Path('person')
(p/'line.wat').write_text('\n'.join(wat)+'\n')
subprocess.run([sys.argv[1] if len(sys.argv)>1 else 'wat2wasm',str(p/'line.wat'),'-o',str(p/'line.wasm')],check=True)
(p/'simd.js').write_text("const tileCode='"+base64.b64encode((p/'line.wasm').read_bytes()).decode()+"'\n")
