// Reference backend and recovery paths, outside the timed runs.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const sharp=require('sharp')
const current=require('../sprint/tiny-vision-5k-v26.4.js')
const next=require('./tiny-vision-5k-v26.5.js')
const bytes=fs.readFileSync(path.join(__dirname,'../../release/vision-5k-v26.bin'))
const packed=fs.readFileSync(path.join(__dirname,'vision-5k-v26.5.bin'))
async function test(){
 let calls=0,cases=0
 for(const simd of [false,true]){
  const a=new current(bytes,{simd}),b=new next(packed,{simd})
  assert.equal(!!a.kernels,simd)
  assert.equal(!!b.kernels,simd)
  for(const [w,h] of [[1,1],[28,31],[64,32],[72,63],[70,64],[80,100]]){
   const data=Uint8Array.from({length:w*h*4},(_,i)=>
    i%4===3?255:Math.imul(i+7,0x9e3779b1)>>>24)
   assert.deepEqual(b.run(data,w,h),a.run(data,w,h))
   cases++
  }
  const img=path.join(process.argv[2],'data','000000313762.jpg')
  const {data,info:{width,height}}=await sharp(img).resize(256,256,{fit:'inside'})
   .toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const expected=a.run(data,width,height)
  assert.deepEqual(b.run(data,width,height),expected)
  const frame={data,width,height}
  const fail=async()=>{calls++;throw Error('No worker available')}
  assert.deepEqual(await b.photoJob(frame,fail,8),expected)
  assert.deepEqual(await b.photoJob(frame,null,1),expected)
  if(!simd)assert.equal(calls,0)
  cases+=3
 }
 assert(calls>=3)
 console.log(JSON.stringify({cases,rejectedWorkerJobs:calls,identical:true}))
}
test().catch(e=>{console.error(e);process.exitCode=1})
