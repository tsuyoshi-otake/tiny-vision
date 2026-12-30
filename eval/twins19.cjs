'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const read=ext=>fs.readFileSync('release/'+ext)
const {TinyVision,cluster,mergeScale,scaleAdditions}=Function('module',read('tiny-vision-5k-v19.js')+
 ';return {TinyVision,cluster,mergeScale,scaleAdditions}')()
const previous=read('vision-5k-v18.bin'),weights=read('vision-5k-v19.bin')
assert.deepEqual(weights.subarray(0,-4),previous)
const model=new TinyVision(weights)
assert.deepEqual([...model.peaks],[3,32,47,40])
for(const [index,value] of [[0,0],[1,14],[1,65],[2,0],[2,101],[3,101]]){
 const broken=Buffer.from(weights)
 broken[previous.length+index]=value
 assert.throws(()=>new TinyVision(broken),/Invalid peak settings/)
}
const raw=[0,4,16].map((x,i)=>({x:x+40,y:50,w:40,h:100,s:8,score:4-i}))
const main=cluster(raw,200,200),local=cluster(raw,200,200,15,.47)
assert.equal(main.length,1)
assert(main[0].x>40)
assert.deepEqual(local.map(d=>d.x),[40,56])
assert(local.every(d=>d.xf.every(Number.isFinite)))
const many=Array.from({length:42},(_,i)=>({...raw[0],x:50*i}))
assert.equal(cluster(many,2200,200).length,15)
assert.equal(cluster(many,2200,200,model.peaks[1]).length,32)
// At the default score, the optional pass cannot replace an accepted box.
const base={...raw[0],score:.7},weak={...raw[0],x:102,score:.25},extra={...weak,score:.8}
assert.deepEqual(mergeScale([base,weak],[extra],.36),[extra,base])
assert.deepEqual(scaleAdditions(model,new Uint8Array(200*200*4),200,200,[base]),[base])
console.log('Verified v19 peak settings, overlap suppression and group cap.')
