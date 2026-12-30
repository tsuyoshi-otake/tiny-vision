'use strict'
const assert=require('node:assert/strict')
const fs=require('node:fs')
const hash=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=fs.readFileSync
const v9=read('release/vision-3k-v9.bin'),v10=read('release/vision-3k-v10.bin')
assert.equal(v10.length,3064)
assert.deepEqual(v10.subarray(-772),v9.subarray(-772))
assert.deepEqual(v10.subarray(0,2265),v9.subarray(0,2265))
assert.deepEqual(v10.subarray(2265,2286),read('person/ratio.bin'))
// Versioned demos are archived in their original commits.
for(const [folder,section,n] of [['primary','check10',85],['supplementary','supplement10',500]]){
 const dir='results/eval10/'+folder+'/'
 const frozen=read(dir+'freeze.json'),manifest=JSON.parse(frozen)
 const summary=JSON.parse(read(dir+'summary.json'))
 assert.equal(hash(frozen),summary.freezeSha256)
 assert.equal(hash(read(dir+'predictions.json.gz')),summary.predictionsSha256)
 assert.equal(hash(read('eval/run10.cjs')),manifest.evaluator)
 for(const tag of ['v9','v10']){
  const stats=summary[section][tag]
  assert.equal(hash(read('release/vision-3k-'+tag+'.bin')),manifest[tag].weights)
  assert.equal(hash(read('release/tiny-vision-3k-'+tag+'.js')),manifest[tag].code)
  assert.equal(stats.images,n)
  assert.equal(stats.F1,2*stats.tp/(stats.n+stats.tp+stats.fp))
 }
}
const Vision=require('../release/tiny-vision-3k-v10.js')
const net=new Vision(v10)
const blank=new Uint8Array(96*128*4)
assert.deepEqual(net.run(blank,96,128),[])
assert.throws(()=>new Vision(v9))
assert.throws(()=>net.run(blank,96,128,{minHeight:0}))
assert.equal(net.mask.predict(blank,96,128,{x:20,y:0,w:60,h:128}).length,2048)
assert(Number.isFinite(net.portrait.predict(blank,96,128)))
assert(Array.isArray(net.run(blank,96,128,{people:false,cars:true,time:0})))
console.log('Verified both v10 cohorts, and four components.')
