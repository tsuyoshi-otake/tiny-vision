'use strict'
const fs=require('node:fs'),path=require('node:path'),test=require('node:test'),assert=require('node:assert/strict')
const {digest,original}=require('../wide26/trace.cjs')
const {pack,unpack,encode,parse}=require('./codec.cjs')
const {gates,sweep,floors}=require('./search.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {examples}=require('./extract.cjs')
const {features}=require('./features.cjs')
const {select,order,prior,additions}=require('./detector.cjs')
const {shortlist}=require('./freeze.cjs')
const load=k=>fs.readFileSync(path.join(__dirname,'vision-'+k+'.bin'))
const {c,rank,body}=unpack(load('refine'))
const box=(x,score=1)=>({x,y:30,w:35,h:85,label:'person',score,peak:.8,patch:.2,q:.4,head:-.8})
const grid={original:[box(0),box(120),box(240)],a:[],
 legacy:[box(360,-.6),box(482,-2)],side:[[box(360),box(482),box(580),box(700)]]}
const row={id:11,width:800,height:480,gt:[box(0),box(360),box(482),box(580)],ignore:[box(700)]}
const obs=features(grid,[[],[]],row.width,row.height,()=>[1,0,0,.5,0,0],c)
const r=order(obs,{bias:0,coef:Array(36).fill(0)})

test('both packed files, training records and selected decisions agree',()=>{
 const records=require('./results/selection.json')
 assert.equal(records.trials,41040)
 assert.deepEqual(shortlist([require('./results/plain.json'),require('./results/hybrid.json')]),records.list)
 for(const m of records.models){
  const bytes=load(m.name),u=unpack(bytes)
  assert.equal(bytes.length,5000)
  assert.deepEqual(bytes.subarray(0,4805),original)
  assert.deepEqual(u.c,m.c)
  assert.deepEqual(pack(body,u.rank,m.c),bytes)
  assert.equal(m.sha256,digest(bytes))
  const stats=require('./results/heads.json').find(t=>t.aux===m.c.aux&&t.mode===m.mode)
  assert.equal(stats.runs.at(-1).sha256,digest(u.rank))
  assert(m.minimumGain>0)
 }
})
test('all settings are byte-exact and malformed files are rejected',()=>{
 for(const hybrid of [0,1])for(const g of gates(hybrid))for(const floor of floors){
  const v={...g,floor,aux:1,local:1}
  assert.deepEqual(parse(encode(v)),v)
 }
 assert.throws(()=>pack(body,rank,{...c,minimum:4}))
 assert.throws(()=>parse(Buffer.from([128,0,0,1,30])))
 assert.throws(()=>unpack(load('refine').subarray(1)))
 for(const i of [1,4807,4840,4971,4995,4999]){
  const bytes=load('single')
  bytes[i]^=1
  assert.throws(()=>unpack(bytes),/checksum/)
 }
})
test('the shared label refers to the same missed person in both branches',()=>{
 const samples=examples(row,grid,obs,47)
 assert.equal(samples.length,8)
 assert.equal(samples.filter(t=>t[4]).length,4)
 assert.equal(samples.filter(t=>t[3]&&!t[2]&&!t[4]).length,1)
 assert(samples.filter(t=>t[4]).every(t=>t[5]===1/Math.sqrt(2)))
 assert(samples.every(x=>x.length===44&&x.every(Number.isFinite)))
})
test('the legacy prefix takes priority, with no double counting at tied scores',()=>{
 assert.equal(r.trusted.length,1)
 const b=additions(r,{...c,floor:50})
 assert.equal(b.length,4)
 assert(b[0].trusted)
 assert.deepEqual(b.map(i=>i.b.x),[360,482,580,700])
 assert.equal(additions(r,{...c,hybrid:0,scope:1,floor:50}).length,2)
 assert.equal(additions(r,{...c,floor:51}).length,1)
 assert.equal(prior(r,c).length,3)
 assert.equal(prior(r,{...c,hybrid:0,veto:51,protect:0}).length,0)
})
test('prefix sweep equals recomputing all candidate floors, including ignored boxes',()=>{
 const baseline=summarize([score(row,grid.original)])
 const cohort={baseline,folds:Array(5).fill(baseline)}
 for(const hybrid of [0,1])for(const scope of [0,1,2]){
  const settings={...c,hybrid,scope,floor:floors.at(-1)}
  const results=sweep([{row,r,fold:0}],cohort,settings)
  for(const [i,floor] of floors.entries()){
   const m=summarize([score(row,select(r,{...settings,floor}))])
   for(const k of ['tp','fp','bgFP','f1'])assert.equal(m[k],results[i][k])
   assert.equal(results[i].addedTP-results[i].learnedTP,hybrid)
  }
 }
})
