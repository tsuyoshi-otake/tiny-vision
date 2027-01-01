'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),sharp=require('sharp')
const {createPool}=require('../photo-pool.cjs')
const Old=require('../release/tiny-vision-5k-v26.1.js')
const Model=require('..')
const bytes=fs.readFileSync('release/vision-5k-v26.bin')

test('trimmed Winograd tiles preserve maps and extra features bit for bit',t=>{
 if(!new Model(bytes).kernels)return t.skip('requires SIMD')
 const w=512,h=384
 const p=Uint8Array.from({length:4*w*h},(_,i)=>Math.imul(i^0x6a987f,5262899)>>>15)
 function init(version){
  const src=fs.readFileSync('release/tiny-vision-5k-v'+version+'.js','utf8')
  const [T,rasterOf]=Function('module',src+';return [TinyVision,rasterOf]')()
  const model=new T(bytes),k=model.kernels,px=p.slice()
  k.begin(px,w,h)
  const r=rasterOf(px)
  return (s,d)=>{
   const size=[Math.ceil(w/s)+6,Math.ceil(h/s)+4]
   const nets=d?[...model.grids,d===2?model.person.net:null]:[model.person.net,null,null]
   let extra
   const maps=k.scan(r,{s,ox:0,oy:0,size},nets,d?(a=>extra=a.slice()):null)
   return [...maps,extra].map(a=>a&&Buffer.from(a.buffer,a.byteOffset,a.byteLength))
  }
 }
 const old=init('26.1'),next=init('26.2')
 for(let i=0;i<128;i++){
  const s=5+i*.21,d=i%3
  assert.deepEqual(next(s,d),old(s,d),'grid '+i+' branch '+d)
 }
})

test('SIMD photo transforms match JS on reflections, interpolation ties and demo photos',async t=>{
 const {kernels}=new Model(bytes)
 if(!kernels)return t.skip('requires SIMD')
 const src=fs.readFileSync('person/mix26.js','utf8')
 const transform=Function(src.slice(src.indexOf('function coords'),src.indexOf('// A transformed view'))+';return transform')()
 let seed=73
 const rand=n=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return Math.floor(n*seed/4294967296)}
 function check(...args){
  const ref=transform(...args),next=transform(...args,kernels)
  assert.deepEqual(next.data,ref.data,'different pixels for '+args.slice(1))
 }
 for(let i=0;i<160;i++){
  const w=i<50?i%6+1:rand(123)+1,h=i<50?rand(6)+1:rand(93)+1
  const p=Uint8Array.from({length:w*h*4},()=>i%2?rand(256):rand(2))
  for(const flip of [0,1]){
   for(const r of [[150,150,0],[62,100,8],[84,133,5],[rand(255)+1,rand(255)+1,rand(51)]])
    check(p,w,h,...r,flip)
  }
 }
 for(const name of ['station','rain','qfront','crossing']){
  const {data,info:{width,height}}=await sharp('samples/'+name+'.webp')
   .ensureAlpha().raw().toBuffer({resolveWithObject:true})
  for(const r of [[150,150,0,1],[62,100,8,0],[84,133,5,1]])check(data,width,height,...r)
 }
})

test('real nested workers reuse models, never pixels, and local retries are exact',async t=>{
 const model=new Model(bytes)
 if(!model.kernels)return t.skip('requires SIMD')
 const {data,info:{width,height}}=await sharp('samples/qfront.webp').resize({width:480})
  .ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const args=[data,width,height],expected=new Old(bytes).run(...args),errors=[]
 assert(expected.length)
 const pool=createPool(bytes,{model,threads:8,onError:e=>errors.push(e.message)})
 try{
  assert.deepEqual(await pool.run(...args),expected)
  const helper=new Model(bytes)
  const transformed=model.photoView(...args,4)
  for(const unavailable of [-2,-3]){
   const seen=[]
   const send=async({view,frame})=>{
    seen.push(view)
    if(view===unavailable)throw Error('split helper unavailable')
    return helper.photoJob(structuredClone(frame),null,8,view)
   }
   assert.deepEqual(await model.photoJob({data,width,height},send,8,4),transformed)
   assert.deepEqual(seen,[-2,-3])
  }
  const jobs=[]
  const fail=async job=>{jobs.push(job.view);throw Error('worker unavailable')}
  assert.deepEqual(await model.photoJob({data,width,height},fail,8),expected)
  assert.deepEqual(jobs.filter(i=>i>0).sort(),[2,3,4])
  assert(jobs.includes(-1))
  data.fill(0)
  assert.deepEqual(await pool.run(...args),[])
  assert.deepEqual(await model.photoJob({data,width,height},fail,8),[])
  assert.equal(jobs.length,4)
  assert.deepEqual(errors,[])
 }finally{await pool.close()}
 await assert.rejects(pool.run(...args),/unavailable/)
})
