// Evaluate one fixed detector. Each image is decoded and scanned only once.
// node train/refine34/eval.cjs --weights MODEL --split combined --images data --jobs 4
// Alternatively pass --manifest data/dev.json instead of --split and --images.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),sharp=require('sharp')
const {parseArgs}=require('node:util')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {api,digest,original}=require('../wide26/trace.cjs')
const {decode,score,paired,sameBoxes}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {inputs,compare,report}=require('../full30/eval.cjs')

const categories=['both','onlyNew','onlyLegacy','neither']
const byCategory=make=>Object.fromEntries(categories.map(k=>[k,make(k)]))
function measure(row,{base,boxes,control,prior,beforeLearned=prior,noProbe,legacy,side}){
 const r=compare(row,base,control,boxes)
 assert(sameBoxes(prior,boxes.slice(0,prior.length)),'Ranker displaced prior boxes')
 assert(prior.every(b=>b.score>=-1)&&boxes.slice(prior.length).every(b=>b.score< -1))
 r.prior=score(row,prior)
 assert(sameBoxes(beforeLearned,boxes.slice(0,beforeLearned.length)))
 r.beforeLearned=score(row,beforeLearned)
 r.learnedAdditions=boxes.length-beforeLearned.length
 r.noProbe=score(row,noProbe)
 r.noProbeChanged=!sameBoxes(boxes,noProbe)
 r.rankerAdditions=boxes.length-prior.length
 const baseline=hits(row,base,r.base),before=hits(row,prior,r.prior),after=hits(row,boxes,r.trial)
 const previous=hits(row,beforeLearned,r.beforeLearned)
 r.learnedCoverage=byCategory(()=>0)
 assert([...before].every(i=>after.has(i)),'Ranker displaced a prior match')
 // Coverage is per person, not pairwise IoU between candidate boxes.
 // Only the one-to-one scorer can assign a final or prior true positive.
 r.byCoverage=byCategory(()=>0)
 r.coverage=byCategory(()=>({missed:0,matchedPrior:0,matchedByRanker:0,matchedFinal:0}))
 for(const [i,gt] of row.gt.entries()){
  const added=after.has(i)&&!before.has(i)
  if(!added&&baseline.has(i))continue
  // The fixed ledgers store [x,y,w,h,...]. Manifests use named fields.
  const rect=Array.isArray(gt)?{x:gt[0],y:gt[1],w:gt[2],h:gt[3]}:gt
  const match=b=>api.iou(b,rect)>=.5
  const key=categories[(side.some(match)?0:2)+(legacy.some(match)?0:1)]
  if(added)r.byCoverage[key]++
  if(after.has(i)&&!previous.has(i))r.learnedCoverage[key]++
  if(baseline.has(i))continue
  const g=r.coverage[key]
  g.missed++
  g.matchedPrior+=+before.has(i)
  g.matchedByRanker+=+added
  g.matchedFinal+=+after.has(i)
 }
 return r
}

function summarize(rows){
 const out=report(rows),t=out.candidate
 const sum=f=>rows.reduce((n,r)=>n+f(r),0)
 out.ablations={}
 for(const key of ['prior','beforeLearned','noProbe']){
  const {baseline,deltaF1Points,paired95Points}=paired(rows.map(r=>r[key]),rows.map(r=>r.trial))
  const changedImages=sum(r=>+(key==='prior'?r.rankerAdditions>0:
      key==='beforeLearned'?r.learnedAdditions>0:r.noProbeChanged))
  out.ablations[key]={baseline,deltaF1Points,paired95Points,changedImages}
 }
 const b=out.ablations.prior.baseline
 const boxes=sum(r=>r.rankerAdditions),tp=t.tp-b.tp,fp=t.fp-b.fp,ignored=t.ignored-b.ignored
 const byCoverage=byCategory(k=>sum(r=>r.byCoverage[k]))
 assert(tp>=0&&fp>=0&&ignored>=0&&tp+fp+ignored===boxes)
 assert.equal(categories.reduce((n,k)=>n+byCoverage[k],0),tp)
 out.ranker={boxes,tp,fp,ignored,byCoverage}
 const u=out.ablations.beforeLearned.baseline
 out.learned={boxes:sum(r=>r.learnedAdditions),tp:t.tp-u.tp,fp:t.fp-u.fp,ignored:t.ignored-u.ignored,
  byCoverage:byCategory(k=>sum(r=>r.learnedCoverage[k]))}
 assert.equal(out.learned.boxes,out.learned.tp+out.learned.fp+out.learned.ignored)
 assert.equal(Object.values(out.learned.byCoverage).reduce((s,a)=>s+a,0),out.learned.tp)
 out.coverage=byCategory(k=>Object.fromEntries(Object.keys(rows[0].coverage[k])
  .map(name=>[name,sum(r=>r.coverage[k][name])])))
 const total=name=>categories.reduce((n,k)=>n+out.coverage[k][name],0)
 assert.equal(total('missed'),out.baseline.fn)
 assert.equal(total('matchedFinal'),out.gtIdentity.candidateVsRelease.new)
 return out
}

async function batch({weights,rows}){
 sharp.cache(false);sharp.concurrency(1)
 const detector=require('./detector.cjs').createDetector(Buffer.from(weights))
 const results=[]
 let runMs=0
 for(const row of rows){
  const {data,width,height}=await decode(row,sharp)
  const t=performance.now(),out=detector.compare(data,width,height)
  runMs+=performance.now()-t
  results.push(measure(row,out))
 }
 return {results,runMs}
}
function worker(input){
 return new Promise((resolve,reject)=>{
  new Worker(__filename,{workerData:input}).once('message',resolve).once('error',reject)
   .once('exit',code=>reject(Error('Worker exited before returning counts, code '+code)))
 })
}
async function main(){
 const start=performance.now(),s={type:'string'}
 const {values:o}=parseArgs({options:{weights:s,manifest:s,images:s,split:s,jobs:s}})
 assert(o.weights,'Specify --weights FILE')
 const weights=fs.readFileSync(o.weights),requested=Number(o.jobs??1)
 assert(weights.length>0&&weights.length<=5000)
 assert(Number.isInteger(requested)&&requested>=1&&requested<=32)
 const {rows,manifestSHA256}=inputs(o)
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length)
 const jobs=Math.min(requested,rows.length)
 // Preserve order for deterministic paired bootstrap draws.
 const parts=await Promise.all(Array.from({length:jobs},(_,i)=>{
  const input={weights,rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs))}
  return jobs===1?batch(input):worker(input)
 }))
 const results=parts.flatMap(p=>p.results),out=summarize(results)
 if(o.split==='combined')out.splits=Object.fromEntries(['val8','check8']
  .map(k=>[k,summarize(results.filter(r=>r.split===k))]))
 const rawImages=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 const settings={split:o.split||'manifest',manifestSHA256,packedBytes:weights.length,sha256:digest(weights),
  baselineSHA256:digest(original),node:process.version,rawImages,
  decoder:rawImages===rows.length?'rgba':'sharp '+sharp.versions.sharp,iou:.5,wideLimit:.37*Math.exp(1.35/2.25),
  control:'Replace the expanded B branch with legacy B predictions, same ranker and decision rules',
  prior:'After verifying base boxes, before all additions',noProbe:'Local probe features zeroed, same ranker',
  beforeLearned:'After adding any trusted legacy B boxes, before learned additions',
  coverage:'Distinct release misses by expanded and legacy B coverage at IoU >= .50',
  referenceCountsMatch:out.drift?out.drift.countChanges===0:null,
  baselineChangedImages:out.drift?.changedImages??null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),
  meanCompareMs:Math.round(100*parts.reduce((sum,p)=>sum+p.runMs,0)/rows.length)/100}
 console.log(JSON.stringify({settings,timing,...out},null,2))
}
module.exports={inputs,compare,measure,summarize}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(out=>parentPort.postMessage(out))
}
