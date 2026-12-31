'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const path=require('node:path'),fs=require('node:fs')
const {crc32}=require('node:zlib')
const {original}=require('../wide26/trace.cjs')
const {powers}=require('./power.cjs')
const {pack,unpack,createDetector,select}=require('./detector.cjs')
const {project,conv}=require('./project.cjs')
const read=name=>fs.readFileSync(path.join(__dirname,name))
const file=read('vision-power.bin'),c=unpack(file)

test('signed overflow uses 11..20, rejects bytes outside printable ASCII',()=>{
 for(const code of [31,127,-1,33.5])assert.throws(()=>powers(code))
 for(const i of [32,66,91,126])for(let j=0;j<10;j++){
  let residue=(BigInt(i)**BigInt(j+11))%(1n<<64n)
  if(residue>=1n<<63n)residue-=1n<<64n
  assert.equal(powers(i)[j],Math.fround(Number(residue)/2**63))
 }
})
test('5000-byte round trip; reject checksum, format and ASCII errors',()=>{
 assert.equal(file.length,5000)
 assert.deepEqual(file.subarray(0,4805),original)
 assert.deepEqual(pack(file.subarray(4809,4932),file.subarray(4932,4992),c),file)
 assert.throws(()=>unpack(file.subarray(0,-1)))
 for(const offset of [0,4805,4809,4995]){
  const variant=Buffer.from(file);variant[offset]=0
  assert.throws(()=>unpack(variant),/Checksum/)
  variant.writeUInt32LE(crc32(variant.subarray(0,-4)),4996)
  assert.throws(()=>unpack(variant))
 }
})
test('dilated convolution agrees with a scalar calculation and its mirror',()=>{
 const a=Float32Array.from({length:80},(_,i)=>Math.cos(i*.767))
 const f=new Float32Array(20)
 conv(a,0,1,c.head.kernel,c.head.bias,f)
 for(let j=0;j<20;j++){
  let z=c.head.bias[j%10]
  for(let t=0;t<48;t++){
   const i=(t>>4)*32+(t&15)
   z+=a[j<10?i:i^8]*c.head.kernel[20*t+j%10]
  }
  assert(Math.abs(f[j]-z/(1+Math.exp(-z)))<1e-5)
 }
 const b=Float32Array.from({length:16},(_,i)=>Math.sin(i))
 const flip=arr=>Float32Array.from(arr,(_,i)=>arr[i^8])
 const x=project(c.head,a,b,1,1,4)[0],y=project(c.head,flip(a),flip(b),1,1,4)[0]
 for(const key of ['w','h','y','score'])assert(Math.abs(x[key]-y[key])<1e-4)
 assert(Math.abs(x.x+y.x+x.w-12)<1e-4)
})
test('top-60 retains the corresponding regression features when replacing rows',()=>{
 const W=11,H=9
 const a=Float32Array.from({length:16*W*(H+4)},(_,i)=>Math.cos(i*.19))
 const b=Float32Array.from({length:16*W*H},(_,i)=>Math.sin(i*.07))
 const single=Array.from({length:W*H},(_,i)=>{
  const cell=new Float32Array(80)
  for(let k=0;k<5;k++)cell.set(a.subarray(16*(i+k*W),16*(i+k*W+1)),16*k)
  const item=project(c.head,cell,b.subarray(i*16,i*16+16),1,1,4)[0]
  item.x+=4*(i%W);item.y+=4*Math.floor(i/W)
  return item
 }).sort((u,v)=>v.score-u.score).slice(0,60)
 const all=project(c.head,a,b,W,H,4)
 assert.equal(all.length,60)
 for(let i=0;i<60;i++)for(const k of ['x','y','w','h','score'])assert(Math.abs(single[i][k]-all[i][k])<1e-5)
})
test('suppression, minimum count and source mask respect the packed settings',()=>{
 const b=(x,score)=>({x,y:1,w:20,h:54,score})
 const base=[b(0,1.7),b(60,.9)]
 const extra=[0,120,121,180].map((x,i)=>({b:b(x,0),source:2,p:.8-i*.2}))
 const out=select({base,extra},{minimum:2,mask:4,add:30,overlap:25})
 assert.deepEqual(out.map(b=>b.x),[0,60,120])
 assert.deepEqual(select({base,extra},{minimum:2,mask:3,add:30,overlap:25}),base)
 assert.deepEqual(select({base,extra},{minimum:3,mask:7,add:30,overlap:25}),base)
})
test('photo path returns the same output with and without diagnostic control',()=>{
 const pix=Uint8Array.from({length:120*140*4},(_,i)=>i%4===3?255:((i>>6)*17)%256)
 const d=createDetector(file),out=d.compare(pix,120,140)
 assert.deepEqual(out.boxes,d.run(pix,120,140))
 assert(Array.isArray(out.control))
})
test('compact scorer uses two sets of 71 projections and keeps the lite control',()=>{
 const {unpackSparse,replaySparse}=require('./sparse.cjs')
 const buf=read('vision-sparse.bin'),cfg=unpackSparse(buf)
 assert.equal(buf.length,5000)
 assert.deepEqual(buf.subarray(0,4805),original)
 assert.equal(cfg.projections.length,142)
 assert(cfg.projections.every(v=>v.length===30))
 assert.deepEqual(cfg.projections[0].subarray(0,10),powers(32))
 assert.deepEqual(cfg.projections[71].subarray(10,20),powers(32+buf[4989]))
 const box=x=>({x,y:0,w:35,h:70,score:2,label:'person',patch:1,q:1,mass:1,peak:1})
 const grid={original:[box(0),box(80),box(160)],legacy:[box(240)]}
 const {base,control,boxes}=replaySparse(grid,320,240,cfg)
 assert.equal(base.length,3)
 assert.equal(control.length,4)
 assert.deepEqual(control,boxes)
 const bad=Buffer.from(buf)
 bad[4941]^=1
 assert.throws(()=>createDetector(bad),/Checksum/)
})
