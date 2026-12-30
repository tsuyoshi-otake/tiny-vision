'use strict'
// Compare the fast path on the local demo poster, without decoding a video.
const fs=require('node:fs'),assert=require('node:assert/strict'),sharp=require('sharp')
function load(version,wasm){
 const code=fs.readFileSync('release/tiny-vision-5k-v'+version+'.js','utf8')
 const Engine=Function('module','WebAssembly',code+';return TinyVision')(undefined,wasm)
 return new Engine(fs.readFileSync('release/vision-5k-v'+version+'.bin'))
}

// Both outputs, including the descriptors used for ranking, must match
// two independent full convolutions with the same arithmetic backend.
for(const wasm of [WebAssembly,undefined]){
 const model=load(23,wasm),main=model.person.net,a=model.grids[0]
 const U=24,V=26,g={U,V,m:Uint8Array.from({length:15*U*V},(_,i)=>i*31%255)}
 const [first,,second]=main.forward(g.m,U,V,0,null,a)
 assert.deepEqual(first,main.run(g))
 assert.deepEqual(second,a.run(g))
}

async function check(){
 const {data,info}=await sharp('samples/crossing.webp').resize(384).ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const run=(m,opts)=>m.run(data,info.width,info.height,{fast:true,...opts})
 const old=load(22,WebAssembly),model=load(23,WebAssembly)
 const previous=run(old,{threshold:-Infinity})
 assert.deepEqual(run(model,{crowds:false,threshold:-Infinity}),previous)
 const base=previous.filter(b=>b.score>=.7),current=run(model)
 assert.ok(current.length>base.length)
 for(const b of base)assert.deepEqual(current.find(e=>e.score===b.score),b)
 assert.deepEqual(run(model,{threshold:1.2}),current.filter(b=>b.score>=1.2))

 // Replace the shared pass with separate calculations on each selected
 // level. Check the actual detections as well as the sampling stride.
 const main=model.person.net,forward=main.forward
 let level=0
 main.forward=function(m,w,h,start,other,a){
  assert.equal(!!a,level++%2===0)
  const primary=forward.call(this,m,w,h,start)
  return a?[primary,undefined,a.forward(m,w,h,0)]:primary
 }
 assert.deepEqual(run(model,{crowds:true}),current)
 assert.ok(level>2)
 console.log('OK v23 fast crowds, v22 compatibility and independent grid parity')
}
check().catch(e=>{console.error(e);process.exitCode=1})
