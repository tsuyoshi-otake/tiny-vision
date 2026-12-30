// Validate byte boundaries, numerical identity of decoded weights and
// the effect of the two continuous bonuses on additional candidates.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const load=require('./model.cjs'),current=load('v16'),old=load('v15')
const read=file=>fs.readFileSync(file)
const weights=read('release/vision-5k-v16.bin')
const code=read('release/tiny-vision-5k-v16.js').toString()
const {TinyVision,distanceTerms,probe}=Function('module',code + '\n'+
 'return {TinyVision,distanceTerms,probe(m,h,b,n,z,head){'+
 'scanPyramid=()=>[0,1];scalePeaks=(net,p,w,h,i)=>i===0?[{b}]:[];'+
 'peakVector=()=>[];scaleScore=()=>z;headLikelihood=()=>head;'+
 'const base=Array.from({length:n},(_,i)=>({x:250+i*15,y:2,w:10,h:42,score:.9}));'+
 'return scaleAdditions(m,null,400,h,base).find(p=>p.x===b.x)}}')()
assert.equal(weights.length,4892)
assert.deepEqual(weights.subarray(0,4230),read('release/vision-5k-v15.bin').subarray(0,4230))
assert.deepEqual(Buffer.concat(current.rank),old.rank)
assert.deepEqual(Buffer.from(current.headWeights),old.headWeights)
assert.deepEqual(current.config.subarray(0,18),old.config)
assert.deepEqual([...current.config.subarray(18)],[60,50,3,60,85,40,65])
for(const idx of [4361,4369,4502,4510,4855,4863]){
 const copy=Buffer.from(weights)
 copy.writeFloatLE(NaN,idx)
 assert.throws(()=>new TinyVision(copy),/classifier scale/)
}
for(const idx of [20,23]){
 const copy=Buffer.from(weights)
 copy[4867+idx]=0
 assert.throws(()=>new TinyVision(copy),/distance settings/)
}
const small={x:10,y:40,w:16,h:40},mid={x:15,y:25,w:45,h:150}
const large={x:20,y:10,w:140,h:360}
const terms=(b,n)=>distanceTerms(current.config,b,400,n)
assert.deepEqual(terms(small,0),[.2,0])
assert.deepEqual(terms(small,5),[.2,.6])
assert.deepEqual(terms(mid,5),[.2,0])
assert.deepEqual(terms(large,0),[.8,0])
assert.ok(terms({h:70},2)[1]<terms(small,2)[1])
assert.ok(terms({h:70},2)[1]>terms({h:70},1)[1])
const check=(b,n,z,head)=>probe(current,400,b,n,z,head)
assert.equal(check(large,0,-1.7,-1),undefined)
assert.equal(check(mid,0,-1.7,5),undefined)
assert.ok(check(large,0,-1.7,5))
assert.equal(check(large,0,-1.7,5).score,check(large,0,-1.7,3).score)
assert.equal(check(small,0,-1,-5),undefined)
assert.ok(check(small,5,-1,-5))
assert.equal(check(small,5,-1,-5).score,check(small,5,-1,.8).score)
console.log('Verified v16 lossless weights, large-person head bonus and group support.')
