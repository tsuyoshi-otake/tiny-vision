'use strict'
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {score,summarize}=require('../wide26/eval.cjs')
const {pack,unpack,encode,parse}=require('./codec.cjs')
const {order,select,decide}=require('./detector.cjs')
const {features}=require('./features.cjs')
const {examples}=require('./extract.cjs')
const {sweep,gates}=require('./choose.cjs')
const {measure,summarize:report}=require('./eval.cjs')
const direct=require('../direct32/codec.cjs')
const sample=fs.readFileSync(path.join(__dirname,'../direct32/vision-direct.bin'))
const {body,rank}=direct.unpack(sample)
const c={...gates(3).next().value,minimum:1,overlap:30,floor:40}
const box=(x,score=1.7,h=100)=>({x,y:10,w:50,h,score,label:'person',
 head:1,peak:1,strength:1,votes:1,mass:1,patch:1,q:1})
const neutral={coef:Array(36).fill(0),bias:0}
const photo={width:640,height:480,gt:[box(0),box(130),box(240)],ignore:[box(320)]}
const grid={original:[box(0)],a:[],legacy:[box(240,-4)],side:[[box(0),box(130),box(240),box(320),box(470)]]}

test('all gate fields including the high bit round-trip in the packed file',()=>{
 for(const m of [0,1,2,3])for(const gate of gates(m))assert.deepEqual(parse(encode(gate)),gate)
 const file=pack(body,rank,c),r=unpack(file)
 assert.equal(file.length,5000)
 assert.deepEqual([r.body,r.rank,r.c],[body,rank,c])
 assert.deepEqual(file.subarray(0,4805),sample.subarray(0,4805))
 assert.throws(()=>unpack(sample),/F33A/)
 assert.throws(()=>direct.unpack(file))
 for(const j of [0,4805,4850,4969,4994,4999]){
  const bad=Buffer.from(file)
  bad[j]^=1
  assert.throws(()=>unpack(bad),/Checksum/)
 }
 for(const change of [{floor:101},{view:4},{nms:0},{minimum:4},{overlap:27}])
  assert.throws(()=>encode({...c,...change}))
})
test('occupied and ignored candidates are excluded, only missed targets with no old B hit get priority',()=>{
 const samples=examples(photo,grid,[[],[]],0)
 assert.deepEqual(samples.map(v=>v.slice(0,3)),[[1,1,0],[1,0,0],[0,0,0]])
 assert(samples.every(v=>v.length===43))
 const none=examples({...photo,gt:[]},grid,[[],[]],0)
 assert(none.every(v=>v[0]===0))
})
test('auxiliary views provide evidence but never introduce a box',()=>{
 const views=[[box(130)],[box(590)]]
 const a=features(grid,640,480,views,3),z=features(grid,640,480,views,0)
 assert.notDeepEqual(a.items[1].x,z.items[1].x)
 const pred=decide(grid,640,480,views,neutral,c)
 assert(!pred.boxes.some(b=>b.x===590))
 assert.deepEqual(pred.boxes.slice(0,pred.base.length),pred.base)
 assert.deepEqual(pred.boxes,pred.noViews)
 const n=report([measure(photo,pred)])
 assert.deepEqual(n.ranker,{boxes:4,tp:2,fp:1,ignored:1})
})
test('a pair of B predictions gives just one vote, and small detections remain protected',()=>{
 const original=[box(0,1),box(170,1,65)],legacy=[box(0)]
 const g={original,legacy,side:[legacy],a:[]}
 const opts={...c,protect:200,vote:1,agreement:50,minimum:3}
 const r=decide(g,640,480,[[],[box(0)]],neutral,opts)
 assert.deepEqual(r.boxes,original)
 assert.deepEqual(r.noViews,[original[1]])
})
test('fast cutoff sweep and full matching agree including near ties, duplicates and ignored detections',()=>{
 const ordered=order(features(grid,640,480,[[],[]],0),neutral,c)
 const images=[{row:photo,r:ordered,targets:[1]}]
 for(const trial of sweep(images,{...c,minimum:0,floor:4})){
  const t=summarize([score(photo,select(ordered,trial.c))])
  for(const k of ['tp','fp','bgFP','f1'])assert.equal(trial[k],t[k])
  assert.equal(trial.novel,+(trial.rankTP>0))
 }
})
