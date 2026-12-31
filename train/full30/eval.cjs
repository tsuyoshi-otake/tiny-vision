// node train/full30/eval.cjs --weights FILE --split combined --images ROOT --jobs 8 [--ablate]
// For train/dev manifests use --manifest FILE instead of --split and --images.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const {original,digest}=require('../wide26/trace.cjs')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {ledger,evaluate}=require('../tail27/eval.cjs')
const {identity,summary}=require('../joint29/eval.cjs')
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

function compare(row,base,control,boxes){
 assert(Array.isArray(control),'Missing control for '+row.id)
 const out={base,control,boxes},counts=evaluate(row,out)
 counts.kept=identity(row,out,counts)
 counts.changed=!sameBoxes(boxes,control)
 return counts
}

async function batch({weights,rows,ablate}){
 sharp.concurrency(1);sharp.cache(false)
 const {createDetector}=require('./detector.cjs')
 // The baseline must run the unmodified release, not our native convolution.
 const release=new Release(original),detector=createDetector(Buffer.from(weights))
 const frozen=ablate?createDetector(Buffer.from(weights),{frozen:true}):null
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row,sharp)
  const start=performance.now()
  const base=release.run(data,w,h)
  const {control,boxes}=detector.compare(data,w,h)
  const reference=frozen?frozen.run(data,w,h):control
  runMs+=performance.now()-start
  const counts=compare(row,base,reference,boxes)
  if(frozen)counts.raw=compare(row,base,control,boxes)
  results.push(counts)
 }
 return {results,runMs}
}

function report(rows){
 const out=summary(rows)
 if(rows[0].raw){
  const {control,controlVsBase,candidateVsControl,gtIdentity}=summary(rows.map(r=>r.raw))
  out.rawComparison={control,controlVsBase,candidateVsControl,gtIdentity}
 }
 return out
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
 assert(weights.length>0&&weights.length<=5000,'Invalid packed size')
 const {rows,manifestSHA256}=inputs(o)
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length,'Duplicate image IDs')
 const requested=Number(o.jobs??1)
 assert(Number.isInteger(requested)&&requested>0&&requested<=32,'Expected 1 to 32 jobs')
 const jobs=Math.min(requested,rows.length)
 // The order of images and paired bootstrap draws must not depend on worker count.
 const parts=await Promise.all(Array.from({length:jobs},(_,i)=>{
  const part={weights,ablate:o.ablate,rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}
  return jobs===1?batch(part):worker(part)
 }))
 const results=parts.flatMap(p=>p.results),runMs=parts.reduce((sum,p)=>sum+p.runMs,0)
 const out=report(results)
 if(o.split==='combined'){
  out.splits=Object.fromEntries(splits.map(k=>[k,report(results.filter(r=>r.split===k))]))
 }
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),manifestSHA256,rawImages,decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,
  node:process.version,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),ablate:o.ablate,
  control:o.ablate?'Generated updates disabled, same selection':'Expanded primary before selection',
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),
  [o.ablate?'meanTripleMs':'meanPairMs']:Math.round(100*runMs/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={inputs,compare,report}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
