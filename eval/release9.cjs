'use strict'
const assert=require('node:assert/strict')
const fs=require('node:fs')
const hash=b=>require('node:crypto').createHash('sha256').update(b).digest('hex')
const read=fs.readFileSync
const v8=read('release/vision-3k-v8.bin'),v9=read('release/vision-3k-v9.bin')
const frozen=read('results/eval9/freeze.json')
const manifest=JSON.parse(frozen),summary=JSON.parse(read('results/eval9/summary.json'))
assert.equal(hash(frozen),summary.freezeSha256)
assert.equal(hash(read('results/eval9/predictions.json.gz')),summary.predictionsSha256)
assert.equal(hash(read('eval/run9.cjs')),manifest.evaluator)
assert.equal(v9.length,3037)
assert.deepEqual(v9.subarray(-772),v8.subarray(-772))
assert.deepEqual(v9.subarray(0,2247),v8.subarray(0,2247))
for(const tag of ['v8','v9']){
 assert.equal(hash(read('release/vision-3k-'+tag+'.bin')),manifest[tag].weights)
 assert.equal(hash(read('release/tiny-vision-3k-'+tag+'.js')),manifest[tag].code)
}
// The historical comparison page lives in the original v9 commit.
const Vision=require('../release/tiny-vision-3k-v9.js')
const net=new Vision(v9)
const blank=new Uint8Array(96*128*4)
assert.deepEqual(net.run(blank,96,128),[])
assert.throws(()=>new Vision(v8))
assert.throws(()=>net.run(blank,96,128,{minHeight:0}))
assert.equal(net.mask.predict(blank,96,128,{x:20,y:0,w:60,h:128}).length,2048)
assert(Number.isFinite(net.portrait.predict(blank,96,128)))
assert(Array.isArray(net.run(blank,96,128,{people:false,cars:true,time:0})))
console.log('Verified v9 runtime, model and evaluation artifacts.')
