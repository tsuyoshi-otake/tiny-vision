// node bench/speed261.cjs [repeats=1] > results/speed26.1.json
// Fixed demo photos, default CPU settings. Time decoded RGBA to returned
// boxes. Counting WASM work runs separately, after all timed calls.
'use strict'
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const assert=require('node:assert/strict')
const Model=require('../release/tiny-vision-5k-v26.1.js')

if(!isMainThread){
 const {bytes,args,view}=workerData
 const net=new Model(bytes)
 assert(net.kernels)
 parentPort.postMessage(net.photoView(...args,view))
}else if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})

// One new worker per transformed view. Include startup, structured copies
// of pixels and weights, detector construction, reply and worker exit.
function helper(bytes,args,view){
 return new Promise((resolve,reject)=>{
  const worker=new Worker(__filename,{workerData:{bytes,args,view}})
  let result
  worker.once('message',boxes=>{result=boxes})
  worker.once('error',reject)
  worker.once('exit',code=>{
   if(!code&&Array.isArray(result))resolve(result)
   else reject(Error('Worker failed for view '+view+' (exit '+code+')'))
  })
 })
}

module.exports={helper}

async function main(){
 const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),sharp=require('sharp')
 const Old=require('../release/tiny-vision-5k-v26.0.js')
 const {measure}=require('./work261.cjs')
 const bytes=fs.readFileSync(path.join(__dirname,'../release/vision-5k-v26.bin'))
 const repeats=Number(process.argv[2]??1)
 assert(Number.isSafeInteger(repeats)&&repeats>0,'Pass a positive integer repeat count')
 const old=new Old(bytes),serial=new Model(bytes),coordinator=new Model(bytes)
 assert(old.kernels&&serial.kernels&&coordinator.kernels)
 const runners={
  baseline:args=>old.run(...args),
  serial:args=>serial.run(...args),
  async parallel(args){
   const tasks=new Map()
   const boxes=await coordinator.runPhoto(...args,view=>{
    const task=helper(bytes,args,view)
    tasks.set(view,task)
    return task
   })
   // A successful serial retry must not masquerade as a parallel timing.
   await Promise.all(tasks.values())
   assert.deepEqual([...tasks.keys()].sort(),[3,4])
   return boxes
  }
 }
 const modes=Object.keys(runners),images=[],rows=[]
 for(const width of [320,640,960])for(const name of ['station','qfront','crossing','rain']){
  const file=path.join(__dirname,'../samples/'+name+'.webp')
  const {data,info}=await sharp(file).resize({width}).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  images.push([data,width,info.height])
  rows.push({name,width,height:info.height,ms:{baseline:[],serial:[],parallel:[]}})
 }
 for(const run of Object.values(runners))await run(images[0])
 const reference=[]
 for(let trial=0;trial<repeats;trial++)for(const [i,args] of images.entries()){
  const row=rows[i]
  for(let k=0;k<modes.length;k++){
   const key=modes[(trial+i+k)%modes.length]
   const start=performance.now()
   const boxes=await runners[key](args)
   row.ms[key].push(Math.round((performance.now()-start)*100)/100)
   reference[i]??=boxes
   assert.deepEqual(boxes,reference[i],row.name+' '+row.width+' '+key)
  }
 }
 for(const [i,args] of images.entries()){
  const row=rows[i]
  row.detections=reference[i].length
  row.work={}
  for(const [key,Constructor] of Object.entries({baseline:Old,serial:Model,parallel:Model})){
   const {boxes,...work}=await measure(Constructor,bytes,args,{},key==='parallel')
   assert.deepEqual(boxes,reference[i])
   row.work[key]=work
  }
 }
 // Check the separate video path once, outside all photo aggregates.
 const video={fast:true}
 const fast=measure(Old,bytes,images[0],video)
 assert.deepEqual(measure(Model,bytes,images[0],video),fast)
 const {boxes,...work}=fast
 const videoParity={name:rows[0].name,width:rows[0].width,detections:boxes.length,work}
 const sum=xs=>xs.reduce((a,b)=>a+b,0)
 function aggregate(set){
  const meanMs={},work={}
  for(const key of modes){
   const times=set.flatMap(row=>row.ms[key])
   meanMs[key]=Math.round(sum(times)*100/times.length)/100
  }
  for(const key of modes){
   work[key]={}
   for(const field of ['scans','cells','products'])work[key][field]=sum(set.map(row=>row.work[key][field]))
  }
  return {images:set.length,meanMs,work}
 }
 const environment={node:process.version,sharp:sharp.versions.sharp,cpu:os.cpus()[0].model.trim(),
  availableParallelism:os.availableParallelism(),platform:process.platform,arch:process.arch}
 const settings={weights:bytes.length,repeats,warmup:'station 320 once per mode',helpers:2}
 const byWidth=[320,640,960].map(width=>({width,...aggregate(rows.filter(row=>row.width===width))}))
 console.log(JSON.stringify({environment,settings,all:aggregate(rows),byWidth,videoParity,rows},null,2))
}
