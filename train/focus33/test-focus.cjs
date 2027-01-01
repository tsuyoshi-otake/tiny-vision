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

test('a saturated classifier remains an addition in both the sweep and the paired report',()=>{
 const r=order(features(grid,640,480,[[],[]],0),{...neutral,bias:1000},c)
 assert.equal(r.ranked[0].p,1)
 const out=select(r,c)
 assert(out.slice(1).every(b=>b.score< -1))
 for(const trial of sweep([{row:photo,r,targets:[1]}],{...c,minimum:0,floor:4})){
  const enabled=trial.c.minimum<=1
  assert.equal(trial.rankTP,enabled?2:0)
  assert.equal(trial.rankFP,enabled?1:0)
 }
})
test('upper bound uses one-to-one matching even when objects overlap',()=>{
 const {capacity}=require('./capacity.cjs')
 const gt=[box(20),box(40)]
 assert.equal(capacity(gt,[box(30)]),1)
 assert.equal(capacity(gt,[box(30),box(15)]),2)
 assert.equal(capacity(gt,[box(30),box(400)]),1)
 assert.equal(capacity(gt,[]),0)
})
test('frozen files use the same regenerated CNN and their selected int4 classifier',()=>{
 const {digest}=require('../wide26/trace.cjs')
 const stats=require('./results/training.json')
 for(const [model,prefix] of [['focus',''],['single','single-']]){
  const bytes=fs.readFileSync(path.join(__dirname,'vision-'+model+'.bin'))
  const dev=require('./results/'+prefix+'dev.json')
  const {body,rank,c}=unpack(bytes)
  assert.equal(digest(bytes),dev.sha256)
  assert.deepEqual(pack(body,rank,c),bytes)
  assert.deepEqual(c,dev.c)
  assert.equal(digest(body),stats.stable.at(-1).sha256)
  const k=stats.calibration.find(o=>o.view===c.view).classifiers.find(o=>o.key===dev.key)
  assert.equal(digest(rank),k.sha256)
 }
})

test('all photo reports match their frozen model and the pooled TP/FP/FN counts',()=>{
 for(const prefix of ['','single-']){
  const read=name=>require('./results/'+prefix+name+'.json')
  const dev=read('dev')
  for(const [name,n] of [['combined',500],['bgtest8',150],['confirm',117],['extra',370]]){
   const r=read(name)
   assert.equal(r.settings.sha256,dev.sha256)
   assert.equal(r.settings.packedBytes,5000)
   assert.equal(r.candidate.images,n)
   if(r.settings.split!=='manifest')assert.equal(r.settings.referenceCountsMatch,true)
   for(const item of [r,...Object.values(r.splits||{})]){
    const {candidate:c,ranker:a,ablations:{noRanker:{baseline:b}}}=item
    assert.equal(c.tp+c.fn,c.people)
    assert.equal(c.f1,2*c.tp/(c.people+c.tp+c.fp||1))
    assert.equal(a.tp+a.fp+a.ignored,a.boxes)
    for(const k of ['tp','fp','ignored'])assert.equal(c[k]-b[k],a[k])
   }
   if(r.splits)for(const k of ['images','people','tp','fp','fn','ignored'])
    assert.equal(r.candidate[k],r.splits.val8.candidate[k]+r.splits.check8.candidate[k])
  }
 }
})
test('capacity is measured against the actual detections immediately before ranking',()=>{
 const report=require('./results/combined.json'),limit=require('./results/capacity.json')
 assert.equal(report.settings.sha256,limit.sha256)
 for(const [key,r] of Object.entries({combined:report,...report.splits})){
  const m=limit[key],prior=r.ablations.noRanker.baseline
  for(const k of ['tp','fp','fn','images','people','f1'])assert.equal(m[k],prior[k])
  assert(m.newOnly.added<=m.gated.added&&m.gated.added<=m.overlapOnly.added)
  assert(m.overlapOnly.added<=m.all.added&&m.all.added<=m.fn)
  assert(r.ranker.tp<=m.gated.added)
  const required=m.tp+m.neededAtFixedFP
  assert(27*required>=13*(m.people+m.fp))
  assert(27*(required-1)<13*(m.people+m.fp))
 }
})
