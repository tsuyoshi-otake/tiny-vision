// node train/tail27/eval.cjs --weights MODEL --manifest DEV.json --jobs 8
// --split val8|check8|bgtest8 --images DIR, or --split combined --images ROOT
// Combined reads ROOT/{val8,check8} once and reports both splits and their union.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),{parseArgs,isDeepStrictEqual}=require('node:util')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {fixed,decode,score,summarize,paired,sameBoxes}=require('../wide26/eval.cjs')
const sha=b=>createHash('sha256').update(b).digest('hex')
const splits=['val8','check8']

function ledger(split,dir){
 const rows=fixed(split,dir),saved=require('../../results/v25.3-'+split+'.json').rows
 assert.equal(saved.length,rows.length)
 return rows.map((r,i)=>{
  const ref=saved[i]
  assert.equal(ref.id??Number(ref.key.slice(split.length)),r.id)
  return {...r,split,reference:ref.boxes}
 })
}
// Published coordinates and scores may differ in their last bits. Measure
// strict equality, size changes, and per-photo matching changes separately.
function drift(boxes,reference){
 if(sameBoxes(boxes,reference))return null
 if(boxes.length!==reference.length)return {lengthChanged:true}
 let xywh=0,confidence=0
 const vector=b=>Array.isArray(b)?b:[b.x,b.y,b.w,b.h,b.score]
 boxes.forEach((box,i)=>{
  const a=vector(box),b=vector(reference[i])
  for(let j=0;j<4;j++)xywh=Math.max(xywh,Math.abs(a[j]-b[j]))
  confidence=Math.max(confidence,Math.abs(a[4]-b[4]))
 })
 return {xywh,confidence}
}
function evaluate(row,{base,boxes,control}){
 const out={id:row.id,split:row.split,base:score(row,base),trial:score(row,boxes)}
 if(control)out.control=score(row,control)
 if(row.reference){
  out.reference=score(row,row.reference)
  out.diff=drift(base,row.reference)
 }
 return out
}
function report(rows){
 const base=rows.map(r=>r.base),trial=rows.map(r=>r.trial)
 const result=paired(base,trial)
 const photos={f1Gains:0,f1Losses:0,f1Ties:0,tpUp:0,tpDown:0,fpUp:0,fpDown:0}
 for(const {base:a,trial:b} of rows){
  // Compare fractions exactly. Both F1s are zero on background photos.
  const d=b.tp*(a.people+a.fp)-a.tp*(b.people+b.fp)
  photos[d>0?'f1Gains':d<0?'f1Losses':'f1Ties']++
  photos.tpUp+=b.tp>a.tp;photos.tpDown+=b.tp<a.tp
  photos.fpUp+=b.fp>a.fp;photos.fpDown+=b.fp<a.fp
 }
 result.perPhoto=photos
 if(rows.every(r=>r.control)){
  const ctrl=rows.map(r=>r.control)
  result.control=summarize(ctrl)
  for(const [k,prev,next] of [['controlVsBase',base,ctrl],['candidateVsControl',ctrl,trial]]){
   const {deltaF1Points,paired95Points}=paired(prev,next)
   result[k]={deltaF1Points,paired95Points}
  }
 }
 if(rows[0].reference){
  const changed=rows.filter(r=>r.diff)
  const countChanges=rows.filter(r=>!isDeepStrictEqual(r.base,r.reference))
  result.reference=summarize(rows.map(r=>r.reference))
  result.drift={exact:!changed.length,changedImages:changed.length,changedIDs:changed.map(r=>r.id),
   countChanges:countChanges.length,countChangedIDs:countChanges.map(r=>r.id),
   lengthChanges:changed.filter(r=>r.diff.lengthChanged).length,
   maxXYWH:Math.max(0,...changed.map(r=>r.diff.xywh??0)),
   maxConfidence:Math.max(0,...changed.map(r=>r.diff.confidence??0))}
 }
 return result
}
async function batch({rows,weights}){
 const model=require('./detector.cjs').createDetector(Buffer.from(weights))
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width,height}=await decode(row)
  const start=performance.now()
  const out=model.compare(data,width,height)
  runMs+=performance.now()-start
  results.push(evaluate(row,out))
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
 assert(!!o.split!==!!o.manifest,'Choose --manifest FILE or --split val8|check8|bgtest8|combined')
 const weights=fs.readFileSync(o.weights),manifest=o.manifest&&fs.readFileSync(o.manifest)
 assert(weights.length>0&&weights.length<=5000,'Invalid packed size')
 const rows=manifest?JSON.parse(manifest):o.split==='combined'
  ?splits.flatMap(name=>ledger(name,path.join(o.images||'.',name))):ledger(o.split,o.images||'.')
 if(manifest)for(const row of rows){
  row.file=path.resolve(o.images||path.dirname(o.manifest),row.file)
  delete row.reference
 }
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length,'Duplicate image IDs')
 const requested=Number(o.jobs??1),jobs=Math.min(requested,rows.length)
 assert(Number.isInteger(requested)&&requested>0,'--jobs must be a positive integer')
 let decoder='ffmpeg'
 try{
  const sharp=require('sharp')
  sharp.concurrency(1);sharp.cache(false)
  decoder='sharp '+sharp.versions.sharp
 }catch(e){if(e.code!=='MODULE_NOT_FOUND')throw e}
 const pieces=Array.from({length:jobs},(_,i)=>({weights,
  rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}))
 const parts=await Promise.all(pieces.map(jobs===1?batch:worker))
 const results=parts.flatMap(p=>p.results),runMs=parts.reduce((sum,p)=>sum+p.runMs,0)
 const out=report(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(splits.map(k=>[k,report(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:sha(weights),
  baselineSHA256:sha(fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v25.bin'))),
  manifestSHA256:manifest?sha(manifest):null,rawImages,decoder:rawImages===rows.length?'rgba':decoder,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,
  baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanPairMs:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={ledger,evaluate,report}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
