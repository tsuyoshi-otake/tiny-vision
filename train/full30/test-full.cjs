'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const path=require('node:path'),fs=require('node:fs')
const {original,Model,digest}=require('../wide26/trace.cjs')
const {decode,base,pack,unpack}=require('./codec.cjs')
const {createDetector,select,encode,parse,prepare}=require('./detector.cjs')
const {createStreams}=require('./streams.cjs')
const {forward}=require('./scan.cjs')
const {grid}=require('./choose.cjs')
const file=fs.readFileSync(path.join(__dirname,'vision-full.bin'))
const {body,settings}=unpack(file),c=parse(settings),nets=base()
const {blocks,heads}=decode(body,nets)

test('5000 bytes including the base, settings and integrity check',()=>{
 assert.deepEqual(file.subarray(0,4805),original)
 assert.equal(file.length,5000)
 assert.deepEqual(pack(body,encode(c)),file)
 assert.throws(()=>unpack(file.subarray(1)),/5000/)
 for(const [offset,value] of [[0,0],[4805,198],[4809,31],[4979,127],[4969,255]]){
  const damaged=Buffer.from(file)
  damaged[offset]=value
  assert.throws(()=>unpack(damaged),/Checksum/)
  damaged.writeUInt32LE(crc32(damaged.subarray(0,-4)),4996)
  assert.throws(()=>unpack(damaged))
 }
})
test('all ten layers and all readouts use the generated weights with mirror symmetry',()=>{
 assert.equal(blocks.length,5)
 for(const {U,V,r,gain} of blocks){
  assert(r>0&&gain>0)
  assert.equal(U.length,320)
  assert.equal(V.length,320)
  for(let j=0;j<10;j++){
   let total=0
   for(let i=0;i<16;i++){
    assert.equal(U[i*20+j],U[(i^8)*20+10+j])
    assert.equal(V[j*16+i],V[(j+10)*16+(i^8)])
    total+=Math.abs(U[i*20+j])+Math.abs(V[j*16+i])
   }
   assert(total>0)
  }
 }
 for(const [i,n] of nets.entries()){
  const head=heads[i].head
  for(let j=0;j<5;j++){
   const k=j*16
   assert.notDeepEqual(head.subarray(k,k+16),n.head.subarray(k,k+16))
   for(let t=0;t<8;t++)assert(head[k+t+8]===(j===1?-1:1)*head[k+t])
  }
 }
})
test('disabling any expanded block changes features on an asymmetric grid',()=>{
 const x=Float32Array.from({length:19*15*16},(_,i)=>i%16===15?0:Math.sin(.37*i)+.1*Math.cos(.73*i))
 for(const [i,n] of nets.entries()){
  const run=b=>forward(n,b,heads[i],x,15,19)
  const y=run(blocks)
  assert.equal(y.length,7*5*16)
  assert(y.every(Number.isFinite))
  for(let k=0;k<5;k++)for(const field of ['r','gain']){
   const off=blocks.map((block,j)=>j===k?{...block,[field]:0}:block)
   assert.notDeepEqual(run(off),y)
  }
 }
})
test('score, veto, location and recovery settings survive packing',()=>{
 const codes=new Set()
 for(const cfg of grid()){
  assert.deepEqual(parse(encode(cfg)),cfg)
  codes.add(encode(cfg).toString('hex'))
 }
 assert.equal(codes.size,3888)
 const q=(x,score)=>({x,y:1,w:28,h:48,head:1.5,score})
 const g={initial:[q(2,1),q(110,1),q(200,4)],peaks:[[],[q(5,0),q(312,-.9)]]}
 const cfg={cut:7,wide:10,shield:10,match:12,blend:5,peers:3,margin:5,overlap:2,bonus:0,vote:0}
 const boxes=select(prepare(g),cfg)
 assert.deepEqual(boxes.map(b=>b.x),[3.5,200,312])
 assert.equal(g.initial[0].x,2)
 assert(boxes[2].score<0)
})
test('zero residuals agree with reference scores and indices, including both shared prefixes',()=>{
 const standard=new Model(original),frozen=createStreams(body,true).model
 const p=Uint8Array.from({length:160*144*4},(_,i)=>i%4===3?255:((i>>5)*17)%256)
 function trace(net){
  const list=[],scan=net.kernels.scan
  net.kernels.scan=function(...args){
   const out=scan.call(this,...args)
   for(const row of out)if(row)list.push(row)
   return out
  }
  net.run(p,160,144)
  return list
 }
 const a=trace(standard),b=trace(frozen)
 assert(a.length>0)
 assert.equal(a.length,b.length)
 for(let i=0;i<a.length;i++){
  assert.equal(a[i].length,b[i].length)
  for(let k=0;k<a[i].length;k+=18){
   assert(Math.abs(a[i][k]-b[i][k])<.0001)
   // Nearly tied cells may exchange order after a change of SIMD backend.
   if(a[i][k+5]!==b[i][k+5])continue
   for(let d=1;d<18;d++)assert(Math.abs(a[i][k+d]-b[i][k+d])<.0001)
  }
 }
 const model=createDetector(file)
 assert.deepEqual(model.run(p,160,144),model.compare(p,160,144).boxes)
 assert.equal(unpack(file).hash,digest(body))
})
