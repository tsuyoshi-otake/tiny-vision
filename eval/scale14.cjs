// Tests for the new photo and video modes. No extra data files or network.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const code=fs.readFileSync('release/tiny-vision-5k-v14.js','utf8')
const weights=fs.readFileSync('release/vision-5k-v14.bin')
const load=require('./model.cjs')
const {TinyVision,scaleScore,headPatch,headLikelihood,mergeScale,tryScore}=Function('module',code+`
return {TinyVision,scaleScore,headPatch,headLikelihood,mergeScale,tryScore(model,base,peak,z,head){
 scanPyramid=()=>[]
 scalePeaks=()=>[{b:peak}]
 peakVector=()=>[]
 scaleScore=()=>z
 headLikelihood=()=>head
 return scaleAdditions(model,null,0,0,base)
}}`)()
const model=load('v14'),off=load('v14off'),strong=load('v14strong')
assert.deepEqual(Buffer.concat([fs.readFileSync('release/vision-5k-v13.bin'),
 ...['scale','peaks','head'].map(k=>fs.readFileSync('person/'+k+'.bin')),model.config]),weights)
assert.equal(weights.length,4834)
for(let i=0;i<3;i++)assert.deepEqual(model.second.conv[i],model.person.net.conv[i])
assert.notDeepEqual(model.second.conv[4],model.person.net.conv[4])
assert.deepEqual([...model.config.slice(5,8)],[20,80,2])
assert.equal(off.config[5],0)
assert.deepEqual([...strong.config.slice(5,8)],[65,0,3])
for(const idx of [3715+713,3715+729,4448+360,4448+368]){
 const bytes=Buffer.from(weights)
 bytes.writeFloatLE(NaN,idx)
 assert.throws(()=>new TinyVision(bytes),/classifier scale/)
}
for(const i of [0,1,2,3,8,9,11,12,13]){
 const bytes=Buffer.from(weights)
 bytes[4820+i]=0
 assert.throws(()=>new TinyVision(bytes),/scale settings/)
}
const rank=Buffer.alloc(733),x=Array(713).fill(0)
for(const i of [0,44,45,152,153,600,601,712]){rank.writeInt8(-2,i);x[i]=1}
for(let j=0;j<5;j++)rank.writeFloatLE(j+1,713+j*4)
assert.equal(scaleScore(x,rank),-35)
const w=85,h=100,p=Uint8Array.from({length:w*h*4},(_,i)=>(i*119+(i>>8))%256)
const saved=p.slice()
const first={x:7,y:0,w:21,h:77,score:3,label:'person'}
const second={...first,x:35,score:-1}
for(const b of [first,second,{...first,x:-4,y:80}]){
 const f=headPatch(p,w,h,b.x,b.y,12)
 assert.equal(f.length,360)
 assert.ok(f.every(Number.isFinite))
 assert.ok(Number.isFinite(headLikelihood(p,w,h,b,model.headWeights)))
}
assert.deepEqual(p,saved)
assert.deepEqual(tryScore(model,[first],second,-.75,-5),[first])
assert.equal(tryScore(model,[first],second,-.75,2).length,2)
assert.deepEqual(tryScore(off,[first],second,-.75,2),[first])
assert.deepEqual(tryScore(model,[first],second,-1.2,20),[first])
assert.equal(tryScore(strong,[first],second,-1.2,20).length,2)
assert.equal(tryScore(model,[first],second,-.5,-20).length,2)
assert.deepEqual(tryScore(model,[first],{...first,x:8},3,20),[first])
assert.equal(mergeScale([first],[second,{...second,x:36}],.36).length,2)
console.log('Verified v14 head bonus, scale sharing, overlap, limits and packed coefficients.')
