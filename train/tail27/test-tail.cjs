'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const path=require('node:path'),fs=require('node:fs')
const {crc32}=require('node:zlib')
const {original}=require('../wide26/trace.cjs')
const {pack,compact,unpack,select,createDetector}=require('./detector.cjs')
const {project}=require('./grid.cjs')
const read=f=>fs.readFileSync(path.join(__dirname,f))
const full=read('vision-tail.bin'),lite=read('vision-lite.bin')
const c=unpack(full),k=unpack(lite)
const b=(x,score=.9,w=32)=>({x,y:5,w,h:80,score,label:'person'})
test('the two checkpoints roundtrip including the unchanged v25 prefix',()=>{
 assert.deepEqual([full.length,lite.length],[5000,4816])
 for(const data of [full,lite]){
  assert.deepEqual(data.subarray(0,4805),original)
  assert.equal(data.readUInt32LE(data.length-4),crc32(data.subarray(0,-4)))
  assert.throws(()=>unpack(data.subarray(1)))
  const corrupt=Buffer.from(data)
  corrupt[4811]^=1
  assert.throws(()=>unpack(corrupt),/Checksum/)
 }
 assert.deepEqual(pack(full.subarray(4809,4929),full.subarray(4929,4989),c),full)
 assert.deepEqual(compact(k),lite)
})
test('the trigger uses the original count, with no duplicate recoveries',()=>{
 const items=[{b:b(200),p:.8},{b:b(201),p:.7},{b:b(300),p:.3}]
 const base=[b(0),b(50),b(100)]
 assert.equal(select({base,old:[],items},c).length,4)
 assert.equal(select({base:base.slice(0,2),old:[],items},c).length,2)
 const old=[b(201,-1),b(300,-1.1)]
 assert.equal(select({base,old,items},c).length,4)
 assert.deepEqual(select({base,old,items},k),select({base,old,items:[]},k))
 assert.deepEqual(select({base,old:[],items},k),base)
})
test('verification protects strong and narrow boxes, and accepts either support source',()=>{
 const base=[b(0,1.6,55),b(100,.9,35),b(200,.9,55)]
 assert.equal(select({base,old:[],items:[]},c).length,2)
 assert.equal(select({base,old:[b(200,-3,55)],items:[]},c).length,3)
 for(const [p,n] of [[.05,3],[.049,2]]){
  const items=[{b:b(200,1,55),p}]
  assert.equal(select({base,old:[],items},c).length,n)
 }
})
test('swapping the 8-channel halves reflects the horizontal regression',()=>{
 const x=Float32Array.from({length:80},(_,i)=>Math.sin(i*.9))
 const y=Float32Array.from({length:16},(_,i)=>Math.cos(i*1.7))
 const flip=a=>Float32Array.from(a,(_,i)=>a[i^8])
 const projectOne=(x,y)=>project(c.head,x,y,1,1,4)[0]
 const a=projectOne(x,y),d=projectOne(flip(x),flip(y))
 for(const key of ['score','y','h','w'])assert(Math.abs(a[key]-d[key])<1e-5)
 assert(Math.abs(a.x+d.x+a.w-12)<1e-5)
})
test('shared control equals the standalone lite detector on synthetic pixels',()=>{
 const p=Uint8Array.from({length:120*140*4},(_,i)=>(i%4===3)?255:((i>>6)*17)%256)
 const net=createDetector(full),r=net.compare(p,120,140)
 assert.deepEqual(r.control,createDetector(lite).run(p,120,140))
 assert.deepEqual(r.boxes,net.run(p,120,140))
})
test('the mixed model reuses wide26 weights and stores all four recovery settings',()=>{
 const {packMix,readMix,add}=require('./mix.cjs')
 const wide=read('../wide26/vision-5k-wide.bin')
 const bytes=read('vision-mix.bin'),params=readMix(bytes)
 assert.equal(bytes.length,5000)
 assert.deepEqual(bytes,packMix(wide,[3,100,10,36]))
 assert.deepEqual(params.c,require('../wide26/detector.cjs').unpack(wide))
 const base=[b(0),b(60),b(120)],prior=[...base,b(200)]
 const out=add(prior,base,[b(205,-.5),b(260,-.8),b(80,-1.1)],params)
 assert.equal(out.length,5)
 assert.equal(out[4].x,260)
 const bad=Buffer.from(bytes)
 bad[4846]^=2
 assert.throws(()=>readMix(bad),/Checksum/)
})
test('the candidate ceiling requires distinct boxes and permits reassignment',()=>{
 const {missed,maximum}=require('./ceiling.cjs')
 const row={gt:[b(0),b(10)],ignore:[]}
 assert.equal(maximum(row.gt,[b(5)]),1)
 assert.equal(maximum(row.gt,[b(5),b(-6)]),2)
 assert.deepEqual(missed(row,[b(5)]),[row.gt[0]])
 assert.equal(maximum(missed(row,[b(0)]),[b(5)]),1)
})
