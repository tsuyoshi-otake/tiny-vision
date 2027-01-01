'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),{createHash}=require('node:crypto'),{crc32}=require('node:zlib')
const sharp=require('sharp')
const Model=require('..'),Legacy=require('../release/tiny-vision-5k-v25.3.js')
const {readMix,createMix}=require('../train/tail27/mix.cjs')
const model=fs.readFileSync('release/vision-5k-v26.bin')
const prefix=fs.readFileSync('release/vision-5k-v25.bin')
const read=file=>fs.readFileSync(file,'utf8')
const still=Function(read('demo/still.js')+';return frameDetector')()
async function pixels(width){
 const img=sharp('samples/qfront.webp').ensureAlpha()
 if(width)img.resize({width})
 const {info,data}=await img.raw().toBuffer({resolveWithObject:true})
 return [data,info.width,info.height]
}

test('ship the exact evaluated mix, with offset-safe decoding and validation',()=>{
 const {settings}=require('../train/tail27/results/mix-combined.json')
 assert.equal(model.length,5000)
 assert.equal(createHash('sha256').update(model).digest('hex'),settings.sha256)
 assert.deepEqual(model,fs.readFileSync('train/tail27/vision-mix.bin'))
 assert.deepEqual(model.subarray(0,4805),prefix)
 const {c,peers,margin,overlap,nms}=readMix(model)
 const copy=Buffer.concat([Buffer.alloc(7),model]).subarray(7)
 const net=new Model(copy)
 copy.fill(0)
 assert.deepEqual(net.mix.recovery,{peers,margin,overlap,nms})
 for(const k of ['bias','weights','table','cap','limit','mask','threshold','vote','align','nms'])
  assert.deepEqual(net.mix[k],c[k])
 for(const at of [0,4804,4805,4829,4860,4999]){
  const bad=Buffer.from(model)
  bad[at]^=1
  assert.throws(()=>new Model(bad),/checksum/)
 }
 for(const at of [4840,4842,4846,4868]){
  const bad=Buffer.from(model)
  bad[at]=0
  bad.writeUInt32LE(crc32(bad.subarray(0,-4)),4996)
  assert.throws(()=>new Model(bad),/T27M/)
 }
 assert.throws(()=>new Model(model.subarray(0,4999)),/Invalid TinyVision weights/)
})
test('photo and actual demo worker match the independent T27M reference including low scores',async()=>{
 const [data,width,height]=await pixels()
 const expected=createMix(model).run(data,width,height)
 assert(expected.some(b=>b.score<.7))
 const net=new Model(model)
 assert.deepEqual(net.run(data,width,height),expected)
 const app=read('demo/app.js')
 const src=app.slice(app.indexOf('  const logic='),app.indexOf('  const path=URL.createObjectURL'))
 const worker=Function('model','frameDetector',src+';return logic')(model,still)
 let response
 const self={postMessage:r=>{response=r}}
 Function('TinyVision','self',worker)(Model,self)
 const frame={data,width,height}
 const opts={mix:true,extended:true,verify:true,fast:false,time:null,threshold:.7}
 const run=changes=>{
  self.onmessage({data:{frame,opts:{...opts,...changes},gpu:false,revision:1,floor:-.4}})
  return response
 }
 assert.deepEqual(run({}).boxes,expected)
 assert.equal(response.reused,false)
 response.boxes[0].x=-1
 assert.deepEqual(run({}).boxes,expected)
 assert.equal(response.reused,true)
 assert.deepEqual(run({mix:false}).boxes,new Legacy(prefix).run(data,width,height))
 assert.equal(response.reused,false)
 assert.deepEqual(run({threshold:1.2}).boxes,new Legacy(prefix).run(data,width,height,{threshold:1.2}))
 assert.equal(response.reused,true)
 assert.deepEqual(run({}).boxes,expected)
 assert.equal(response.reused,true)
})
test('legacy models, video, nonstandard photos and time tracking retain compatibility',async()=>{
 const args=await pixels(320)
 const old=new Legacy(prefix),net=new Model(model)
 assert.deepEqual(new Model(prefix).run(...args),old.run(...args))
 for(const options of [{mix:false},{threshold:1.2},{extended:false},{verify:false},{verify:'support'},
                       {minHeight:48},{people:false},{fast:true,time:1},{fast:true,time:1.1,crowds:false}])
  assert.deepEqual(net.run(...args,options),old.run(...args,options))
 net.reset()
 const expected=createMix(model).run(...args)
 const baseline=new Legacy(prefix)
 assert.deepEqual(net.run(...args,{time:.25}),baseline.tracker.update(expected,.25))
 const small=new Uint8Array(4*16*16)
 assert.deepEqual(net.run(small,16,16),[])
})
test('scalar observations and a partial SIMD retry do not duplicate proposals',async()=>{
 const args=await pixels(300)
 const plain=new Model(model,{simd:false})
 const old=new Legacy(prefix,{simd:false})
 const expected=plain.run(...args)
 assert.deepEqual(plain.run(...args,{mix:false}),old.run(...args))
 const net=new Model(model)
 if(!net.kernels)return
 // Use a model from the same scope as the simulated error.
 const [Retry,Failure]=Function('module',read('release/tiny-vision-5k-v26.1.js')+';return [TinyVision,KernelMemoryError]')()
 const retry=new Retry(model)
 const scan=retry.kernels.scan
 let observed=0
 retry.kernels.scan=function(...parts){
  const z=scan.apply(this,parts)
  if(parts[3]&&++observed===2)throw new Failure('test')
  return z
 }
 const actual=retry.run(...args)
 assert.equal(observed,2)
 assert.deepEqual(actual,expected)
})
