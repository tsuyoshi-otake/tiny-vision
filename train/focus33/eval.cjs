// node train/focus33/eval.cjs --weights FILE --split combined --images ROOT --jobs 4
// For development and confirmation use --manifest FILE in place of --split and --images.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {original,digest}=require('../wide26/trace.cjs')
const {decode,score,sameBoxes,paired}=require('../wide26/eval.cjs')
const {inputs,compare,report}=require('../full30/eval.cjs')

// One detector call per image. The ranker only appends boxes below -1,
// so removing its additions cannot change any preceding GT assignment.
function measure(row,{base,lite,control,boxes,noViews}){
 const r=compare(row,base,control,boxes)
 r.raw=compare(row,base,lite,boxes)
 const noRanker=boxes.filter(b=>b.score>=-1)
 r.rankerAdditions=boxes.length-noRanker.length
 r.noRanker=score(row,noRanker)
 r.noViews=score(row,noViews)
 r.viewsChanged=!sameBoxes(boxes,noViews)
 return r
}

function summarize(rows){
 const out=report(rows)
 const {candidate:t}=out
 out.ablations={}
 for(const k of ['noViews','noRanker']){
  const {baseline,deltaF1Points,paired95Points}=paired(rows.map(r=>r[k]),rows.map(r=>r.trial))
  const changedImages=rows.filter(r=>k==='noViews'?r.viewsChanged:r.rankerAdditions).length
  out.ablations[k]={baseline,deltaF1Points,paired95Points,changedImages}
 }
 const b=out.ablations.noRanker.baseline
 const n=rows.reduce((sum,r)=>sum+r.rankerAdditions,0)
 const tp=t.tp-b.tp,fp=t.fp-b.fp,ignored=t.ignored-b.ignored
 assert(tp>=0&&fp>=0&&ignored>=0&&tp+fp+ignored===n)
 out.ablations.rankerAdditions=n
 out.ranker={boxes:n,tp,fp,ignored}
 return out
}

async function batch({weights,rows}){
 sharp.concurrency(1);sharp.cache(false)
 const {createDetector}=require('./detector.cjs')
 const detector=createDetector(Buffer.from(weights))
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row,sharp)
  const start=performance.now()
  const out=detector.compare(data,w,h)
  runMs+=performance.now()-start
  results.push(measure(row,out))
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
 assert(weights.length>0&&weights.length<=5000,'Invalid packed size')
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
 const out=summarize(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(['val8','check8'].map(k=>[k,summarize(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),manifestSHA256,rawImages,decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),
  control:'Same selection with original B predictions in place of generated filters',
  rawComparisonControl:'Release with legacy B recovery only',
  noViews:'Same selection with supplemental views removed',
  noRanker:'Exclude final boxes with score below -1',
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,
  baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanCompareMs:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={inputs,compare,measure,summarize}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
