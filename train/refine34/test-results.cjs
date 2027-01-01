'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const {models}=require('./results/selection.json')
const load=name=>require('./results/'+name+'.json')

test('the learned increment excludes the trusted legacy prefix in every report',()=>{
 for(const [key,images] of [['combined',500],['bgtest8',150],['confirm',117],['extra',370]]){
  const data=load(key)
  for(const {name,bytes,sha256} of models){
   assert.deepEqual(data.settings.models[name],{bytes,sha256})
   assert.equal(data[name].candidate.images,images)
   if(key==='combined'||key==='bgtest8')assert.equal(data[name].drift.countChanges,0)
   for(const part of [data,...Object.values(data.splits||{})]){
    const {baseline,candidate:v,ablations:a,ranker:r,learned:l,coverage}=part[name]
    assert.equal(v.tp+v.fn,v.people)
    assert.equal(v.f1,2*v.tp/(v.people+v.tp+v.fp||1))
    for(const [prefix,add] of [[a.prior,r],[a.beforeLearned,l]]){
     for(const k of ['tp','fp','ignored'])assert.equal(v[k]-prefix.baseline[k],add[k])
     assert.equal(add.tp+add.fp+add.ignored,add.boxes)
     assert.equal(Object.values(add.byCoverage).reduce((s,n)=>s+n,0),add.tp)
    }
    assert.equal(Object.values(coverage).reduce((s,k)=>s+k.missed,0),baseline.fn)
    assert(l.boxes<=r.boxes)
   }
   if(data.splits)for(const k of ['people','images','tp','fp','fn','ignored','smallWideTP'])
    assert.equal(data[name].candidate[k],data.splits.val8[name].candidate[k]+data.splits.check8[name].candidate[k])
  }
 }
})
test('fixed-ledger misses are attributed consistently across both splits',()=>{
 const data=load('combined')
 for(const {name} of models){
  const {val8,check8}=data.splits
  for(const split of [val8,check8])assert(split[name].coverage.both.missed>0)
  for(const [group,counts] of Object.entries(data[name].coverage)){
   for(const [field,n] of Object.entries(counts))
    assert.equal(n,val8[name].coverage[group][field]+check8[name].coverage[group][field])
   assert.equal(counts.matchedFinal,counts.matchedPrior+counts.matchedByRanker)
  }
 }
})
test('local probe and development audit reference the frozen weights',()=>{
 const dev=load('refine-dev'),audit=load('diagnosis'),verify=load('verify')
 assert(verify.parity)
 assert.deepEqual(verify.sha256,models.map(t=>t.sha256))
 assert.equal(dev.sha256,audit.sha256)
 assert.equal(dev.c.floor,audit.sweep[0].floor)
 assert.equal(dev.learned.tp,audit.sweep[0].addedTP)
 assert.equal(dev.learned.fp,audit.sweep[0].addedFP)
 assert.deepEqual(dev.ablations.beforeLearned.baseline,audit.beforeLearned)
 assert.equal(dev.coverage.both.missed,audit.shared)
 assert.equal(dev.coverage.both.matchedFinal,audit.priorHits+audit.sweep[0].addedBoth)
})
test('pairwise timings compare each model with exactly the same release',()=>{
 const control=load('combined').settings.release
 for(const {name,sha256} of models){
  const timing=load(name+'-times')
  assert.equal(timing.sha256.standard,control)
  assert.equal(timing.sha256.refine34,sha256)
  assert(timing.parity)
 }
})
