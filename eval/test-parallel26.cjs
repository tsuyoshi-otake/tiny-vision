'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),{Worker}=require('node:worker_threads')
const sharp=require('sharp'),Model=require('..')
const bytes=fs.readFileSync('release/vision-5k-v26.bin')
const app=fs.readFileSync('demo/app.js','utf8')
const still=Function(fs.readFileSync('demo/still.js','utf8')+';return frameDetector')()
const source=app.slice(app.indexOf('  const logic='),app.indexOf('  const script=new Blob'))
const logic=Function('model','frameDetector',source+';return logic')(bytes,still)
const script=`
 const {parentPort,workerData}=require('node:worker_threads')
 const TinyVision=require(${JSON.stringify(require.resolve('..'))})
 const self={postMessage:data=>parentPort.postMessage(data)}
 ${logic}
 self.onmessage({data:workerData})
`
const opts={mix:true,extended:true,verify:true,fast:false,time:1,threshold:.7}
function start(nav={},fail,Engine=Model){
 const self={location:{href:'blob:demo'}},started=[],closed=[],errors=[],timers=new Map()
 function timer(f,ms){
  if(ms!==15000)return setTimeout(f,ms)
  const id={}
  timers.set(id,f)
  return id
 }
 function cancel(id){if(!timers.delete(id))clearTimeout(id)}
 class Helper{
  constructor(url){this.url=url}
  postMessage(job){
   this.view=job.view
   started.push([this.url,this.view])
   if(job.view===fail)throw Error('cannot clone pixels')
   this.thread=new Worker(script,{eval:true,workerData:job})
   this.thread.once('message',data=>this.onmessage({data}))
   this.thread.once('error',error=>{errors.push(error);this.onerror({preventDefault(){}})})
  }
  terminate(){closed.push(this.view);this.thread?.terminate()}
 }
 Function('TinyVision','self','Worker','navigator','setTimeout','clearTimeout',logic)(
  Engine,self,Helper,{hardwareConcurrency:4,...nav},timer,cancel)
 const scan=(frame,changes={},gpu=false)=>new Promise(resolve=>{
  self.postMessage=resolve
  self.onmessage({data:{frame,opts:{...opts,...changes},revision:1,floor:-.4,gpu}})
 })
 return {started,closed,errors,scan,retire:()=>{for(const f of timers.values())f()}}
}
test('mixed demo photo uses three isolated helpers, caches results and retries a failed view',async t=>{
 const net=new Model(bytes)
 if(!net.kernels)return t.skip('requires SIMD')
 const {data,info:{width,height}}=await sharp('samples/qfront.webp').resize({width:480}).ensureAlpha().raw().toBuffer({resolveWithObject:true})
 const frame={data,width,height},expected=net.run(data,width,height)
 assert.ok(expected.length)
 for(const fail of [undefined,4]){
  const {scan,started,closed,errors,retire}=start({},fail)
  const result=await scan(frame,{},!!fail)
  if(fail)assert.equal(result.gpu,false)
  assert.equal(result.time,1)
  assert.equal(result.reused,false)
  assert.deepEqual(result.boxes,expected)
  result.boxes[0].x=-1
  const repeat=await scan(frame)
  assert.equal(repeat.reused,true)
  assert.deepEqual(repeat.boxes,expected)
  assert.deepEqual(started.sort(),[['blob:demo',2],['blob:demo',3],['blob:demo',4]])
  assert.deepEqual(closed,fail?[4]:[])
  retire()
  assert.deepEqual(closed.sort(),[2,3,4])
  assert.deepEqual(errors,[])
 }
})
test('small frames, light settings and constrained devices keep the synchronous CPU path',async()=>{
 class Serial{
  mix=true
  kernels=true
  run(){return []}
 }
 const frame={width:480,height:320}
 for(const nav of [{hardwareConcurrency:2},{deviceMemory:2},{}]){
  const {scan,started}=start(nav,null,Serial)
  if(Object.keys(nav).length)await scan(frame)
  else{
   await scan({width:240,height:160})
   for(const changes of [{fast:true},{mix:false},{verify:false},{threshold:1.2}])await scan(frame,changes)
  }
  assert.deepEqual(started,[])
 }
})
