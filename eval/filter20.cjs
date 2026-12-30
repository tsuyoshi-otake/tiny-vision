'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=path=>fs.readFileSync(path)
const {TinyVision,keepBase,baseEvidence,scaleAdditions}=Function('module',
 read('release/tiny-vision-5k-v20.js')+';return {TinyVision,keepBase,baseEvidence,scaleAdditions}')()
const weights=read('release/vision-5k-v20.bin'),old=read('release/vision-5k-v19.bin')
const raw=read('person/filter20.bin'),pack=require('../pack-rank.cjs')
assert.deepEqual(weights.subarray(0,old.length),old)
assert.deepEqual(weights.subarray(4849,4973),pack(raw.subarray(0,143),8))
const padded=Buffer.concat([Buffer.of(1,2,3),weights,Buffer.of(4)])
const model=new TinyVision(padded.subarray(3,-1))
const {buffer,byteOffset,byteLength}=model.verifier
assert.deepEqual(Buffer.from(buffer,byteOffset,byteLength),raw.subarray(0,143))
assert.deepEqual(Array.from(model.guard),[60,20,2,170])
assert.deepEqual(weights.subarray(-4),raw.subarray(-4))
for(const [offset,value] of [[0,0],[0,101],[1,100],[1,0],[2,101],[3,69]]){
 const corrupt=Buffer.from(weights)
 corrupt[4973+offset]=value
 assert.throws(()=>new TinyVision(corrupt),/Invalid verification settings/)
}
for(const [i,value] of [[4965,0],[4965,-1],[4969,NaN],[4969,Infinity]]){
 const corrupt=Buffer.from(weights)
 corrupt.writeFloatLE(value,i)
 assert.throws(()=>new TinyVision(corrupt),/Invalid classifier scale/)
}
// Force the rejection path to ensure that the guards work even at very low logits.
const w=180,h=200,p=new Uint8Array(w*h*4),streams=[[],[],[],[]]
const box={x:70,y:55,w:40,h:90,score:1,label:'person'}
const check=b=>keepBase(model,p,w,h,b,[b],streams)
const features=baseEvidence(model,p,w,h,box,[box],streams)
assert.equal(features.length,135)
assert.ok(features.every(Number.isFinite))
model.verifier=new DataView(new ArrayBuffer(143))
model.verifier.setFloat32(135,1,true)
model.verifier.setFloat32(139,-10,true)
assert.equal(check(box),false)
for(const tweak of [{x:0},{x:140},{y:0},{y:110},{h:120},{score:1.7}]){
 assert.equal(check({...box,...tweak}),true)
}
const found=verify=>scaleAdditions(model,p,w,h,[box],verify).filter(b=>b.score>=.7)
assert.deepEqual(found(true),[])
assert.deepEqual(found(false),[box])
model.verifier.setFloat32(139,0,true)
assert.equal(check(box),true)
assert.deepEqual(found(true),[box])
console.log('Verified v20 coefficient parity, guards, optional filtering and invalid inputs.')
// The new verifier can only discard original detections. Any shift in score,
// coordinates, or ordering of the surviving boxes is a regression.
let images=0
for(const split of ['val8','check8','bgtest8']){
 const rows=version=>JSON.parse(read('results/'+version+'-'+split+'.json')).rows
 const before=rows('v19'),after=rows('v20')
 assert.equal(after.length,before.length)
 for(const [i,row] of before.entries()){
  const next=after[i]
  assert.equal(row.key??row.id,next.key??next.id)
  let j=0
  for(const b of next.boxes){
   while(j<row.boxes.length&&JSON.stringify(row.boxes[j])!==JSON.stringify(b))j++
   assert.ok(j<row.boxes.length,split+' row '+i)
   j++
  }
 }
 images+=after.length
}
assert.equal(images,650)
console.log('Only deletions in the saved v20 boxes on all 650 images.')
