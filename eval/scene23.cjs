// Boundary cases for the two standard photo checks and appended settings.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const bytes=fs.readFileSync('release/vision-5k-v23.bin')
const src=fs.readFileSync('release/tiny-vision-5k-v23.js','utf8')
const {TinyVision,peerScore22,keepBase}=Function('module',src+
 ';return {TinyVision,peerScore22,keepBase}')()
const m=new TinyVision(Buffer.concat([Buffer.of(0),bytes]).subarray(1))
assert.deepEqual([...m.scene],[2,35])
assert.deepEqual([...m.video],[2,3,20])
assert.throws(()=>new TinyVision(bytes.subarray(0,-1)),/weights/)
for(const [index,value] of [[0,0],[1,0],[1,100],[2,0],[3,0],[4,101]]){
 const bad=Buffer.from(bytes)
 bad[bad.length-5+index]=value
 assert.throws(()=>new TinyVision(bad),/settings/)
}
const zero=new Float64Array(84)
const score=(h,count,s)=>peerScore22(m.peerWeights,zero,{h,score:s},count,m.scene)
assert.equal(score(74,1,1),-Infinity)
assert.equal(score(75,3,1),-Infinity)
const bias=Buffer.from(m.peerWeights).readFloatLE(88)
for(const raw of [-1,0,1]){
 const expected=.5*(raw+.4+bias-Math.log(35/65))
 assert.ok(Math.abs(score(74,2,raw)-expected)<1e-10)
}
// Hold the verifier probability at 25% between the two cutoffs.
const x=new Float64Array(135),verifier=new DataView(new ArrayBuffer(143))
verifier.setFloat32(139,Math.log(25/75),true)
const test=Function('baseEvidence','return '+keepBase.toString())(()=>x)
const keep=(b={},support=false)=>test({...m,verifier},null,300,300,
 {x:100,y:100,w:40,h:75,score:1,...b},[],[],support)
x[64]=x[72]=-1.01
assert.equal(keep(),false)
for(const protectedBox of [{x:0},{y:0},{score:1.7},{h:180},{h:74}])assert.ok(keep(protectedBox))
assert.equal(keep({},true),false)
x[0]=m.config[6]/100
assert.ok(keep())
x[0]=0
x[64]=x[72]=-1
assert.ok(keep())
console.log('Verified v23 scene thresholds and protected detections.')
