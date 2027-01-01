// node train/direct32/eval.cjs --weights FILE --split combined --images ROOT --jobs 4
// For development and confirmation use --manifest FILE in place of --split and --images.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {original,digest}=require('../wide26/trace.cjs')
const {decode}=require('../wide26/eval.cjs')
const {inputs,compare}=require('../full30/eval.cjs')

// Keep the same image, original predictions and matching rules for all
// comparisons. The lite path uses only the legacy B recovery rule.
async function batch({weights,rows}){
 sharp.concurrency(1);sharp.cache(false)
 const {createAudit,audit}=require('./audit.cjs')
 const detector=createAudit(Buffer.from(weights))
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row,sharp)
  const start=performance.now()
  const out=detector(data,w,h),{base,control,boxes,lite}=out
  runMs+=performance.now()-start
  const counts=compare(row,base,control,boxes)
  counts.raw=compare(row,base,lite,boxes)
  counts.audit=audit(row,out)
  results.push(counts)
 }
 return {results,runMs}
}

function worker(input){
 return new Promise((resolve,reject)=>{
  const w=new Worker(__filename,{workerData:input})
  w.once('message',resolve).once('error',reject)
  w.once('exit',code=>reject(Error('Worker exited without results, code '+code)))
 })
}

async function main(){
 const start=performance.now(),str={type:'string'}
 const {values:o}=parseArgs({options:{weights:str,split:str,manifest:str,images:str,jobs:str}})
 assert(o.weights,'Specify --weights FILE')
 const weights=fs.readFileSync(o.weights)
 assert.equal(weights.length,5000)
 const {rows,manifestSHA256}=inputs(o)
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length,'Duplicate image IDs')
 const requested=Number(o.jobs??1)
 assert(Number.isInteger(requested)&&requested>0&&requested<=32,'Expected 1 to 32 jobs')
 const jobs=Math.min(requested,rows.length)
 // Keep rows in manifest order, regardless of which worker finishes first.
 const parts=await Promise.all(Array.from({length:jobs},(_,i)=>{
  const part={weights,rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}
  return jobs===1?batch(part):worker(part)
 }))
 const results=parts.flatMap(p=>p.results),runMs=parts.reduce((sum,p)=>sum+p.runMs,0)
 const {summarize:report}=require('./audit.cjs')
 const out=report(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(['val8','check8'].map(k=>[k,report(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),manifestSHA256,rawImages,decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),
  control:'Same selection with original B predictions in place of generated filters',
  rawComparisonControl:'Release with legacy B recovery only',
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,
  baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanCompareMs:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={inputs,compare}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
