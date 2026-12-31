// node train/power28/eval.cjs --weights MODEL --manifest data/dev.json --jobs 2
// --split combined --images data, or --split bgtest8 --images data/bgtest8
// Keep the tail27 matcher, frozen ledger checks and paired bootstrap unchanged.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {original,digest}=require('../wide26/trace.cjs')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {ledger,evaluate,report}=require('../tail27/eval.cjs')
const splits=['val8','check8']

function inputs({split,images,manifest}){
 assert(!!split!==!!manifest,'Choose --manifest FILE or --split val8|check8|bgtest8|combined')
 if(manifest){
  const source=fs.readFileSync(manifest)
  const rows=JSON.parse(source).map(r=>({...r,reference:undefined,
   file:path.resolve(images||path.dirname(manifest),r.file)}))
  return {rows,manifestSHA256:digest(source)}
 }
 const rows=split==='combined'?splits.flatMap(k=>ledger(k,path.join(images||'.',k))):ledger(split,images||'.')
 return {rows,manifestSHA256:null}
}
// An evaluation-only control. Rerank identical B peaks with the same cutoffs
// but separately fitted linear weights. No second file is needed at inference.
function compareFits(weights,linear){
 const {unpackSparse,replaySparse}=require('./sparse.cjs')
 const {extract}=require('../tail27/grid.cjs'),engine=require('../tail27/tap.cjs').tap()
 const a=unpackSparse(weights),b=unpackSparse(linear)
 assert(weights.subarray(4987,4996).equals(linear.subarray(4987,4996)))
 assert(b.coef.slice(30).every(x=>x===0))
 b.projections=[]
 return {compare(p,w,h){
  const grid=extract(engine,p,w,h,[],a)
  const {base,boxes}=replaySparse(grid,w,h,a)
  return {base,boxes,control:replaySparse(grid,w,h,b).boxes}
 }}
}
async function batch({weights,rows,linear}){
 sharp.concurrency(1);sharp.cache(false)
 const detector=linear?compareFits(Buffer.from(weights),Buffer.from(linear)):
   require('./detector.cjs').createDetector(Buffer.from(weights))
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width,height}=await decode(row,sharp)
  const start=performance.now()
  const out=detector.compare(data,width,height)
  runMs+=performance.now()-start
  assert(Array.isArray(out.control),'Missing disabled-branch control for '+row.id)
  const counts=evaluate(row,out)
  counts.changed=!sameBoxes(out.boxes,out.control)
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
function summary(rows){
 const out=report(rows)
 // A new score or coordinate can change a box without affecting TP/FP.
 out.candidateVsControl.boxChangedImages=rows.filter(r=>r.changed).length
 out.candidateVsControl.tpOrFpChangedImages=rows.filter(({trial:t,control:c})=>t.tp!==c.tp||t.fp!==c.fp).length
 return out
}
async function main(){
 const start=performance.now(),str={type:'string'}
 const {values:o}=parseArgs({options:{weights:str,split:str,manifest:str,images:str,jobs:str,linear:str}})
 assert(o.weights,'Specify --weights FILE')
 const weights=fs.readFileSync(o.weights),linear=o.linear&&fs.readFileSync(o.linear)
 assert(weights.length>0&&weights.length<=5000,'Invalid packed size')
 const {rows,manifestSHA256}=inputs(o)
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length,'Duplicate image IDs')
 const requested=Number(o.jobs??1)
 assert(Number.isInteger(requested)&&requested>0&&requested<=32,'Expected 1 to 32 jobs')
 const jobs=Math.min(requested,rows.length)
 // Contiguous slices in input order keep seeded bootstrap draws independent of worker count.
 const parts=await Promise.all(Array.from({length:jobs},(_,i)=>{
  const piece={weights,linear,rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}
  return jobs===1?batch(piece):worker(piece)
 }))
 const results=parts.flatMap(p=>p.results),runMs=parts.reduce((sum,p)=>sum+p.runMs,0)
 const out=summary(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(splits.map(k=>[k,summary(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),manifestSHA256,rawImages,decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),control:linear?'refitted linear ranker':weights.toString('latin1',4805,4809)==='P28S'?'lite27':'same scorer without power proposals',
  linearSHA256:linear&&digest(linear),
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanPairMs:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
