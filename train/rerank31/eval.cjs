// node train/rerank31/eval.cjs --weights FILE --split combined --images ROOT --jobs 8 --ablate
// For development and confirmation use --manifest FILE in place of --split and --images.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {original,digest}=require('../wide26/trace.cjs')
const {decode}=require('../wide26/eval.cjs')
const {inputs,compare:measure,report}=require('../full30/eval.cjs')

// Check the exact release prefix before matching. Then check GT identities
// independently, since appended boxes could otherwise win a score-order tie.
function compare(row,base,control,boxes){
 for(const detections of [control,boxes]){
  assert.deepEqual(detections.slice(0,base.length),base,'Changed v25.3 prefix at '+row.id)
 }
 const out=measure(row,base,control,boxes)
 assert.equal(out.kept.candidateVsRelease,out.base.tp,'Lost release match at '+row.id)
 assert.equal(out.kept.controlVsRelease,out.base.tp,'Control lost release match at '+row.id)
 return out
}

async function batch({weights,rows,ablate}){
 sharp.concurrency(1);sharp.cache(false)
 const {createDetector}=require('./detector.cjs')
 const detector=createDetector(Buffer.from(weights))
 const frozen=ablate?createDetector(Buffer.from(weights),{frozen:true}):null
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row,sharp)
  const start=performance.now()
  const {base,control,boxes,shared}=detector.compare(data,w,h)
  // Reuse only the unmodified release pass. The expanded CNN is run again
  // with its learned updates disabled, keeping the ranker and gates fixed.
  const zero=frozen?.compare(data,w,h,shared)
  runMs+=performance.now()-start
  if(zero)assert.deepEqual(zero.base,base,'Ablation baseline mismatch at '+row.id)
  const counts=compare(row,base,zero?zero.boxes:control,boxes)
  if(zero)counts.raw=compare(row,base,control,boxes)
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
 const {values:o}=parseArgs({options:{weights:str,split:str,manifest:str,images:str,jobs:str,
  ablate:{type:'boolean',default:false}}})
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
  const part={weights,ablate:o.ablate,rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}
  return jobs===1?batch(part):worker(part)
 }))
 const results=parts.flatMap(p=>p.results),runMs=parts.reduce((sum,p)=>sum+p.runMs,0)
 const out=report(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(['val8','check8'].map(k=>[k,report(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),manifestSHA256,rawImages,decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),ablate:o.ablate,
  control:o.ablate?'Generated updates disabled, same ranker and gates':'Old score gate without learned ranker',
  releasePrefixPreserved:true,referenceCountsMatch:out.drift?out.drift.countChanges===0:null,
  baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanCompareMs:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={inputs,compare,report}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
