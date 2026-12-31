// node train/wide26/test-model.cjs path/to/packed.bin
// With no argument, use a synthetic model. Neither mode reads a photo ledger.
'use strict'
const fs=require('node:fs'),test=require('node:test'),assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {original}=require('./trace.cjs')
const Model=require('../../release/tiny-vision-5k-v25.3.js')
const {readHead,project}=require('./proposals.cjs')
const {pack,unpack,rank,createDetector}=require('./detector.cjs')

const head=Buffer.alloc(30)
head.set([0x87,0x1f,0,0,1,0,0,0,1])
head.set([112,112,96,128,128, -8,-24,-48,0,0],20)
const scorer=Buffer.alloc(127)
scorer.fill(128,115,123)
scorer[0]=1
scorer[115]=80 // retain the input score at 1/16, so boxes still have a ranking
scorer.writeFloatLE(1,123)
const bytes=process.argv[2]?fs.readFileSync(process.argv[2]):pack(head,scorer)

test('5,000-byte round trip, intact v25 prefix, length and checksum enforcement',()=>{
 assert.equal(bytes.length,5000)
 assert.deepEqual(bytes.subarray(0,4805),original)
 assert.equal(crc32(bytes.subarray(0,4996)),bytes.readUInt32LE(4996))
 const c=unpack(bytes)
 assert.deepEqual(pack(c.head,bytes.subarray(4869,4996),c),bytes)
 assert.throws(()=>pack(head.subarray(1),scorer))
 assert.throws(()=>pack(head,scorer.subarray(1)))
 assert.throws(()=>unpack(bytes.subarray(0,-1)),/5000/)
 assert.throws(()=>unpack(Buffer.concat([bytes,Buffer.alloc(1)])),/5000/)
 for(const i of [0,4809,4842,4869,4999]){
  const bad=Buffer.from(bytes)
  bad[i]^=1
  assert.throws(()=>unpack(bad),/checksum/)
 }
})

test('signed low nibble first, per-output scales and signed biases',()=>{
 const a=readHead(head)
 assert.deepEqual(Array.from(a.head.slice(0,8)),[3.5,-4,-.5,.5,0,0,0,0])
 assert.deepEqual([a.head[8],a.head[16]],[.5,.25])
 assert.deepEqual(Array.from(a.bias),[-.5,-.5,-1,0,0])
 assert.throws(()=>readHead(head.subarray(1)))
})

test('top cells use both halves, stable ties and antisymmetric x regression',()=>{
 // Row-major cells 1 and 2 tie. Cell 3 arrives last and displaces cell 2.
 const a=new Float32Array(4*16)
 a[8]=1
 a[16]=2
 a[32+8]=2
 a[48]=3
 a[48+8]=1
 const out=project(readHead(head),a,2,2,2,.5,2)
 assert.deepEqual(out.map(b=>[b.score,b.x,b.y,b.w,b.h]),[[13.5,0,1,12,24],[6.5,0,-2.5,12,24]])
 assert.deepEqual([out[0].f[0],out[0].f[8]],[2,1])
})

test('ranker decodes signed weights, block boundaries and the last partial block',()=>{
 const data=Buffer.from(scorer)
 data[0]=-3
 data[15]=6
 data[114]=-1
 data[115]=116
 data[116]=140
 data.writeFloatLE(-.75,123)
 const c=unpack(pack(head,data))
 assert.equal(c.weights.length,115)
 const x=new Float32Array(115)
 x[0]=-3
 x[15]=x[114]=1
 assert.equal(rank([{x}],c)[0].z,14.75)
})

// Two simple silhouettes give a nonempty v25.3 reference without fixture files.
function silhouettes(w,h){
 const p=new Uint8Array(w*h*4)
 const figures=[[60,16,150],[149,30,120]]
 for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k+=4){
  let value=190
  for(const [cx,top,size] of figures){
   const u=Math.abs(x-cx)/size,v=(y-top)/size
   if((v-.075)**2+u*u<.07**2)value=30
   if(v>.125&&v<.55&&u<.12)value=60
   if(v>.54&&v<1&&Math.abs(u-.064)<.05)value=45
  }
  p[k]=p[k+1]=p[k+2]=value
  p[k+3]=255
 }
 return p
}
test('shared and independent photo inference preserve v25.3 and return identical boxes',()=>{
 const w=210,h=190,p=silhouettes(w,h)
 const reference=new Model(original).run(p,w,h)
 assert(reference.length>0)
 // A trained scorer may reject both silhouettes. Force a second pass with a
 // positive bias so parity also covers nonempty NMS and voting results.
 const positive=pack(unpack(bytes).head,scorer)
 for(const data of [bytes,positive]){
  const a=createDetector(data,{share:true}).compare(p,w,h)
  const b=createDetector(data,{share:false}).compare(p,w,h)
  assert.deepEqual(a.base,reference)
  assert.deepEqual(a,b)
  if(data===bytes)assert.deepEqual(createDetector(data).run(p,w,h),a.boxes)
  if(data===positive)assert(a.boxes.length>0)
  for(const box of a.boxes){
   assert([box.x,box.y,box.w,box.h,box.score].every(Number.isFinite))
   assert(box.w>0&&box.h>0)
  }
 }
})
