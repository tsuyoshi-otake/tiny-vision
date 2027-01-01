'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const path=require('node:path'),fs=require('node:fs')
const {crc32}=require('node:zlib')
const {original,Model}=require('../wide26/trace.cjs')
const {evaluate}=require('../tail27/eval.cjs')
const {identity,hits,summary}=require('./eval.cjs')
const {pack,unpack,createDetector,prepare,select}=require('./detector.cjs')
const {createGrid,verifyPacked}=require('./grid.cjs')
const file=fs.readFileSync(path.join(__dirname,'vision-joint.bin')),c=unpack(file)
const box=(x,score=1)=>({x,y:0,w:28,h:50,score})

test('round trip both formats, including the omitted zero biases',()=>{
 assert.equal(file.length,5000)
 assert.deepEqual(file.subarray(0,4805),original)
 assert.equal(c.body[90],0)
 assert.equal(c.body[120],0)
 assert.deepEqual(pack(c.body,file.subarray(4931,-9),c),file)
 const small=pack(c.body,Buffer.alloc(0),{...c,floor:0})
 assert.equal(small.length,4940)
 assert.deepEqual(unpack(small).body,c.body)
 assert.throws(()=>unpack(file.subarray(1)),/length/)
 const broken=Buffer.from(file)
 broken[4809]=127
 assert.throws(()=>unpack(broken),/Checksum/)
 broken.writeUInt32LE(crc32(broken.subarray(0,-4)),4996)
 assert.throws(()=>unpack(broken),/printable ASCII/)
})

test('SIMD uses the trained shared B5 and main head, preserving the prefix of the network',()=>{
 const grid=createGrid(c.body),b=grid.model.grids[1]
 const before=new Model(original).grids[1]
 for(let i=0;i<4;i++){
  assert.deepEqual(b.conv[i].weights,before.conv[i].weights)
  assert.deepEqual(b.conv[i].bias,before.conv[i].bias)
 }
 assert.notDeepEqual(b.conv[4].weights,before.conv[4].weights)
 assert.notDeepEqual(b.head,before.head)
 const frozen=createGrid(c.body,true).model.grids[1]
 assert.deepEqual(frozen.conv[4].weights,before.conv[4].weights)
 assert.deepEqual(frozen.head,before.head)
 verifyPacked(grid.model)
 b.head[1]+=1
 assert.throws(()=>verifyPacked(grid.model))
})

test('same count can mask a lost person and a different newly detected person',()=>{
 const a=box(10),b=box(100)
 const row={id:1,gt:[a,b],ignore:[]},out={base:[a],control:[a],boxes:[b]}
 const counts=evaluate(row,out)
 counts.kept=identity(row,out,counts)
 counts.changed=true
 const r=summary([counts])
 assert.deepEqual(r.gtIdentity.candidateVsRelease,{kept:0,new:1,lost:1})
 assert.deepEqual([...hits({...row,gt:[a,a]},[a],{tp:1})],[1])
})

test('evidence protects a weak wide box, refines its position and does not mutate the input',()=>{
 const grid={original:[box(0),box(80),box(160,3)],legacy:[box(4,0)],side:[]}
 const cfg={...c,coef:null,floor:0,peers:10}
 const prepared=prepare(grid,220,100,cfg)
 assert.deepEqual(select(prepared,cfg).map(b=>b.x),[2,160])
 assert.deepEqual(select(prepared,{...cfg,protect:0,blend:0}),grid.original)
 assert.equal(grid.original[0].x,0)
 grid.side.push(box(80))
 assert.deepEqual(select(prepare(grid,220,100,cfg),cfg).map(b=>b.x),[2,80,160])
})

test('primary control and user-facing single pass agree with the adapted detector',()=>{
 const p=Uint8Array.from({length:160*144*4},(_,i)=>i%4===3?255:((i>>6)*17)%256)
 const d=createDetector(file),out=d.compare(p,160,144)
 assert.deepEqual(out.control,createGrid(c.body).model.run(p,160,144))
 assert.deepEqual(out.boxes,d.run(p,160,144))
})

test('diagnostic controls remove only the requested parameter updates',()=>{
 const {models}=require('./effects.cjs')
 const family=models(c.body)
 const b=k=>family[k].model.grids[1]
 assert.deepEqual(b('noMain').conv[4].weights,b('joint').conv[4].weights)
 assert.deepEqual(b('noMain').conv[4].bias,b('joint').conv[4].bias)
 assert.deepEqual(b('noB5').head,b('joint').head)
 assert.deepEqual(b('noB5').bias,b('joint').bias)
 const {kernel}=require('./codec.cjs').decode(c.body)
 assert.equal(kernel.filter(x=>x!==0).length,375)
})

test('all published evaluation and calibration reports refer to the shipped bytes',()=>{
 const {digest}=require('../wide26/trace.cjs')
 const sha=digest(file)
 const dev=require('./results/dev.json')
 assert.equal(sha,dev.hash)
 assert.equal(sha,dev.choices[0].sha256)
 assert.equal(sha,require('./results/frozen.json').hash)
 assert.equal(sha,require('./results/times.json').sha256.joint29)
 assert.equal(sha,require('./results/effects.json').sha256)
 const primary=require('./results/primary.json')
 assert.equal(c.hash,primary.models.find(x=>x.strength===dev.strength).hash)
 for(const name of ['combined','bgtest8','confirm','extra']){
  const r=require('./results/'+name+'.json')
  assert.equal(r.settings.sha256,sha)
  assert.equal(r.settings.packedBytes,file.length)
  if(r.reference)assert.equal(r.settings.referenceCountsMatch,true)
  for(const split of [r,...Object.values(r.splits||{})]){
   const changes=split.gtIdentity.candidateVsRelease
   assert.equal(changes.kept+changes.new,split.candidate.tp)
   assert.equal(changes.kept+changes.lost,split.baseline.tp)
  }
 }
})
