// node bench/coco262.cjs <flat JPEG directory> [workers=3] [optional-output.jsonl]
// Compare the default CPU photo path across two release engines with exactly
// the same v26 weights. The two lists are the fixed val8 and check8 splits.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const sharp=require('sharp')
const root=path.resolve(__dirname,'..')
const read=name=>fs.readFileSync(path.join(root,name))
const hash=data=>createHash('sha256').update(data).digest('hex')
const versions=['v26.1','v26.2']
const engines=versions.map(v=>'release/tiny-vision-5k-'+v+'.js')
const weights=read('release/vision-5k-v26.bin')
const splits=['val8','check8']
const reference=JSON.parse(read('train/tail27/results/mix-combined.json'))
assert.equal(weights.length,5000)
assert.equal(hash(weights),reference.settings.sha256)

function inputs(folder,labels,split){
 const rows=read('corpus/'+split+'.csv').toString().trim().split(/\r?\n/).slice(1)
 assert.equal(rows.length,reference.splits[split].candidate.images)
 assert.equal(labels.length,rows.length)
 return rows.map((line,i)=>{
  const [id,digest]=line.split(',')
  assert.equal(labels[i].id,Number(id))
  return {split,id,digest,file:path.join(folder,id.padStart(12,'0')+'.jpg')}
 })
}

function iou({x,y,w,h},[u,v,a,b]){
 const z=Math.max(0,Math.min(x+w,u+a)-Math.max(x,u))*Math.max(0,Math.min(y+h,v+b)-Math.max(y,v))
 return z/(w*h+a*b-z||1)
}

// Same priority, one-to-one assignment, tie handling and ignored regions as
// eval/pose11.py. Do not discard the recovered detections with negative scores.
function match(boxes,{gt,ignore}){
 const seen=new Set()
 let ignored=0
 for(const box of boxes){
  let high=.5,best=-1
  gt.forEach((g,i)=>{
   const score=iou(box,g)
   if(!seen.has(i)&&score>=high){best=i;high=score}
  })
  if(best>=0)seen.add(best)
  else if(ignore.some(g=>iou(box,g)>=.5))ignored++
 }
 return {people:gt.length,tp:seen.size,fp:boxes.length-seen.size-ignored,ignored}
}

function summary(rows,expected){
 const sum=k=>rows.reduce((s,row)=>s+row[k],0)
 const counts={images:rows.length,people:sum('people'),tp:sum('tp'),fp:sum('fp'),ignored:sum('ignored')}
 counts.fn=counts.people-counts.tp
 for(const [k,n] of Object.entries(counts))assert.equal(n,expected[k],k)
 return {...counts,f1:2*counts.tp/(counts.people+counts.tp+counts.fp)}
}

// Replay the full eight-lane photo scheduler without requiring 8 OS threads
// per image. Clone messages just as a worker would. A synchronous helper
// must never attach the coordinator's pixel array to a different WASM heap.
function assisted(Model,bytes,setup=()=>{}){
 const engines=Array.from({length:8},()=>new Model(bytes))
 engines.forEach(setup)
 assert(engines.every(model=>model.kernels),'WebAssembly SIMD required')
 return async frame=>{
  const counts={view2:0,view3:0,view4:0,support0:0,detail4:0,support3:0,support4:0}
  const tasks=[]
  function execute({frame,view=0,secondHeight=0},from=0){
   const lane=view===-2?5:view<0?(from===0?1:from+3):view
   if(view)counts[view===-2?'detail4':view<0?'support'+from:'view'+view]++
   const send=job=>{
    const task=Promise.resolve().then(()=>execute(structuredClone(job),view)).then(result=>{
     assert(job.view<0?result!=null:Array.isArray(result),'Helper fallback')
     return structuredClone(result)
    })
    tasks.push(task)
    return task
   }
   return engines[lane].photoJob(frame,send,8,view,secondHeight)
  }
  const boxes=await execute({frame})
  // The application can retry failed jobs locally. Do not count a retry
  // as a successful comparison of the assisted path.
  await Promise.all(tasks)
  return {boxes,counts}
 }
}

function taskCounts(rows){
 const counts={}
 for(const row of rows)for(const [key,n] of Object.entries(row.counts))counts[key]=(counts[key]||0)+n
 for(const [key,n] of Object.entries(counts))assert(n>0,'Unexercised helper '+key)
 return counts
}

async function run({jobs,shard,items}){
 sharp.cache(false)
 sharp.concurrency(1)
 const models=engines.map(file=>new (require(path.join(root,file)))(weights))
 assert(models.every(model=>model.kernels),'WebAssembly SIMD required')
 const photo=assisted(models[1].constructor,weights)
 for(let i=shard;i<items.length;i+=jobs){
  const {file,digest,id}=items[i]
  const image=fs.readFileSync(file)
  assert.equal(hash(image),digest,id)
  const {data,info:{width,height}}=await sharp(image).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const [base,next]=models.map(m=>m.run(data,width,height))
  assert.deepEqual(next,base,'Detection mismatch for '+id)
  const {boxes,counts}=await photo({data,width,height})
  assert.deepEqual(boxes,base,'Assisted detection mismatch for '+id)
  parentPort.postMessage({i,height,boxes:base,counts})
 }
}
async function main(){
 const [folder,jobsArg='3',details]=process.argv.slice(2),jobs=Number(jobsArg)
 assert(folder&&Number.isInteger(jobs)&&jobs>0&&jobs<=32,'Pass a JPEG folder and 1 to 32 workers')
 const labels=JSON.parse(read('results/pose11-boxes.json'))
 const items=splits.flatMap(split=>inputs(folder,labels[split],split))
 const annotations=splits.flatMap(split=>labels[split])
 const rows=[]
 await Promise.all(Array.from({length:jobs},(_,shard)=>new Promise((resolve,reject)=>{
  const worker=new Worker(__filename,{workerData:{jobs,shard,items}})
  worker.on('message',({i,height,boxes,counts})=>{
   assert.equal(height,annotations[i].height)
   rows[i]={split:items[i].split,id:annotations[i].id,...match(boxes,annotations[i]),boxes,counts}
  })
  worker.on('error',reject)
  worker.on('exit',code=>code?reject(Error('Worker exited '+code)):resolve())
 })))
 const settings={js:engines.map(file=>hash(read(file))),weights:hash(weights),bytes:weights.length,
  sharp:sharp.versions.sharp,node:process.version,iou:.5}
 const results={}
 for(const split of splits)results[split]=summary(rows.filter(r=>r.split===split),reference.splits[split].candidate)
 results.combined=summary(rows,reference.candidate)
 const jsonl=rows.map(row=>JSON.stringify(row)+'\n').join('')
 if(details)fs.writeFileSync(details,jsonl,{flag:'wx'})
 console.log(JSON.stringify({settings,identical:rows.length,tasks:taskCounts(rows),results,rowsSHA256:hash(jsonl)},null,2))
}
if(require.main===module)(isMainThread?main():run(workerData)).catch(e=>{console.error(e);process.exit(1)})
module.exports={assisted}
