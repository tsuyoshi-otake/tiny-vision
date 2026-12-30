// The two residual streams preserve existing predicted boxes and reuse exactly
// the same first two convolutions. Also exercise the non-Wasm fallback.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=file=>fs.readFileSync(file)
const code=read('release/tiny-vision-5k-v15.js').toString()
const weights=read('release/vision-5k-v15.bin')
const old=read('release/vision-5k-v14.bin')
const load=require('./model.cjs')
const model=load('v15'),ref=load('v14')
const {TinyVision,scaleScore,mergeScale,probe}=Function('module',code+'\n'+
 'return {TinyVision,scaleScore,mergeScale,probe(model,base,peak,z,head,branch){'+
 'scanPyramid=()=>[0,1];scalePeaks=(m,p,w,h,i)=>i===branch?[{b:peak}]:[];'+
 'peakVector=()=>[];scaleScore=()=>z;headLikelihood=()=>head;'+
 'return scaleAdditions(model,null,0,0,base)}}')()
assert.deepEqual(Buffer.concat([old.subarray(0,3045),read('person/deltas.bin'),
 read('person/rank.bin'),read('person/head.bin'),model.config]),weights)
assert.deepEqual([...model.config],[32,127,36,120,55,20,80,2,42,50,31,69,5,24,15,250,35,135])
assert.equal(weights.length,4950)
for(let k of ['conv','head','bias'])assert.deepEqual(model.grids[0][k],ref.second[k])
for(let i=0;i<2;i++)assert.deepEqual(model.grids[1].conv[i],model.person.net.conv[i])
assert.notDeepEqual(model.grids[1].conv[2],model.person.net.conv[2])
for(const idx of [4230+153,4230+161,4395+153,4395+161,4560+360,4560+368]){
 const bytes=Buffer.from(weights)
 bytes.writeFloatLE(NaN,idx)
 assert.throws(()=>new TinyVision(bytes),/classifier scale/)
}
for(const idx of [3045,3357]){
 const bytes=Buffer.from(weights)
 bytes[idx]=0
 assert.throws(()=>new TinyVision(bytes),/rANS/)
}
for(const idx of [0,1,2,3,8,9,11,12,13,14,15,17]){
 const bytes=Buffer.from(weights)
 bytes[4932+idx]=0
 assert.throws(()=>new TinyVision(bytes),/scale settings/)
}
const r=Buffer.alloc(165),x=Array(153).fill(0)
for(const i of [0,44,45,152]){r.writeInt8(-2,i);x[i]=1}
for(let j=0;j<3;j++)r.writeFloatLE(j+1,153+j*4)
assert.equal(scaleScore(x,r),-9)
const first={x:7,y:0,w:21,h:77,score:3,label:'person'}
const second={...first,x:35,score:-1}
for(const i of [0,1]){
 assert.equal(probe(model,[first],second,-.6,2.8,i).length,2)
 assert.deepEqual(probe(model,[first],second,-1.1,100,i),[first])
 assert.equal(probe(model,[first],second,-.3,-50,i).length,2)
 assert.deepEqual(probe(model,[first],first,20,3,i),[first])
}
assert.equal(probe(model,[first],second,-.5,0,0).length,2)
assert.equal(probe(model,[first],second,-.5,0,1).length,1)
assert.equal(mergeScale([first],[second,{...second,x:36}],.36).length,2)
for(const wasm of [WebAssembly,undefined]){
 const T=Function('module','WebAssembly',code+';return TinyVision')({},wasm)
 const [a,b]=new T(weights).grids
 for(const [U,V] of [[9,15],[15,22],[92,71],[10,17]]){
  const g={m:Uint8Array.from({length:U*V*15},(_,i)=>(i*119+(i>>8))%256),U,V}
  const [one,two]=a.pair(g,b)
  for(const [calc,expected] of [[one,a.run(g)],[two,b.run(g)]]){
   assert.deepEqual(calc,expected)
   assert.deepEqual(calc.fm,expected.fm)
  }
 }
}
console.log('Verified two v15 grids, shared activations, rankers and head score limits.')
