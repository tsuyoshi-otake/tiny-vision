// Read-only, paired evaluation of one frozen candidate against v25.3.
// node train/wide26/eval.cjs --manifest dev11.json --images ROOT --weights candidate.bin
// node train/wide26/eval.cjs --split val8 --images JPEG_DIR --weights candidate.bin --jobs 4
// Replace --weights FILE with --dual to test the untrained second pass.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto'),{parseArgs}=require('node:util')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const root=path.resolve(__dirname,'../..')
const read=file=>fs.readFileSync(path.join(root,file))
const sha=buf=>createHash('sha256').update(buf).digest('hex')
const wideLimit=.37*Math.exp(1.35/2.25)
const groups={
 small:b=>b.h<75,wide:b=>b.w/b.h>wideLimit,
 smallWide:b=>b.h<75&&b.w/b.h>wideLimit,smallOther:b=>b.h<75&&b.w/b.h<=wideLimit,
 largeWide:b=>b.h>=75&&b.w/b.h>wideLimit,largeOther:b=>b.h>=75&&b.w/b.h<=wideLimit
}
function box(b){
 if(Array.isArray(b)){
  const [x,y,w,h,score]=b
  b={x,y,w,h,score}
 }
 assert([b.x,b.y,b.w,b.h].every(Number.isFinite)&&b.w>0&&b.h>0,'Invalid XYWH')
 return b
}
function iou(a,b){
 const area=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*
            Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 return area/(a.w*a.h+b.w*b.h-area)
}
// Match globally before counting subgroups. On equal IoU the last GT wins,
// exactly as Python max((IoU, index)) in eval/pose11.py. Ignore uses IoU.
function score(row,boxes){
 const gt=row.gt.map(box),ignore=row.ignore.map(box),seen=new Set()
 assert(gt.every(b=>b.h>=32),'Expected pose11 GT. Move people below 32 px into ignore.')
 const predictions=boxes.map(box)
 assert(predictions.every(b=>Number.isFinite(b.score)),'Missing or non-finite score')
 let fp=0,ignored=0
 for(const b of predictions.sort((a,b)=>b.score-a.score)){
  let best=.5,id=-1
  gt.forEach((g,i)=>{
   if(seen.has(i))return
   const u=iou(b,g)
   if(u>=best){id=i;best=u}
  })
  if(id>=0)seen.add(id)
  else if(ignore.some(g=>iou(b,g)>=.5))ignored++
  else fp++
 }
 const bg=!gt.length&&!ignore.length
 const counts={people:gt.length,tp:seen.size,fp,ignored,backgrounds:+bg,bgFP:bg?fp:0,bgWithFP:+(bg&&fp>0)}
 for(const [name,filter] of Object.entries(groups)){
  counts[name]=gt.filter(filter).length
  counts[name+'TP']=gt.filter((b,i)=>seen.has(i)&&filter(b)).length
 }
 return counts
}
function f1(n,t,f){return 2*t/(n+t+f||1)}
function summarize(rows){
 assert(rows.length,'No evaluation images')
 const counts={}
 for(const row of rows)for(const [k,v] of Object.entries(row))counts[k]=(counts[k]||0)+v
 const {people:n,tp,fp}=counts
 const out={images:rows.length,...counts,fn:n-tp,precision:tp/(tp+fp||1),recall:tp/(n||1),f1:f1(n,tp,fp)}
 for(const name of Object.keys(groups))out[name+'Recall']=counts[name]?counts[name+'TP']/counts[name]:null
 return out
}
function paired(base,trial,draws=10000){
 assert(base.length===trial.length&&base.length>0)
 assert(base.every((b,i)=>b.people===trial[i].people))
 const seed=2601,deltas=[]
 let state=seed
 for(let k=0;k<draws;k++){
  let n=0,t=0,f=0,u=0,v=0
  for(let j=0;j<base.length;j++){
   state=(Math.imul(1664525,state)+1013904223)>>>0
   const i=Math.floor(state/2**32*base.length)
   n+=base[i].people;t+=base[i].tp;f+=base[i].fp;u+=trial[i].tp;v+=trial[i].fp
  }
  deltas.push(100*(f1(n,u,v)-f1(n,t,f)))
 }
 deltas.sort((a,b)=>a-b)
 const a=summarize(base),b=summarize(trial)
 return {baseline:a,candidate:b,deltaF1Points:100*(b.f1-a.f1),seed,draws,
  paired95Points:a.people?[deltas[Math.floor(draws*.025)],deltas[Math.ceil(draws*.975)-1]]:null}
}
function fixed(split,dir='.'){
 const size={val8:200,check8:300,bgtest8:150}[split]
 assert(Number.isInteger(size),'Use val8, check8 or bgtest8')
 const rows=JSON.parse(read('results/pose11-boxes.json'))[split]
 const dims=split==='bgtest8'?null:JSON.parse(read('results/'+split+'-boxes.json'))
 const ledger=read('corpus/'+split+'.csv').toString().trim().split(/\r?\n/).slice(1)
 assert.equal(rows.length,size);assert.equal(ledger.length,size)
 return rows.map((r,i)=>{
  const [id,sha256]=ledger[i].split(','),stem=id.padStart(12,'0')
  assert.equal(Number(id),r.id)
  assert(/^[0-9a-f]{64}$/.test(sha256))
  if(dims){assert.equal(dims[i].key,split+stem);assert.equal(dims[i].height,r.height)}
  return {...r,width:dims?.[i].width,file:path.join(dir,stem+'.jpg'),sha256}
 })
}
function decodeFFmpeg(bytes){
 const {execFileSync}=require('node:child_process')
 const pam=execFileSync('ffmpeg',['-nostdin','-v','error','-threads','1','-filter_threads','1',
  '-noautorotate','-i','pipe:0','-frames:v','1','-pix_fmt','rgba','-c:v','pam','-f','image2pipe','pipe:1'],
  {input:bytes,maxBuffer:128*1024*1024})
 const end=pam.indexOf('ENDHDR\n')
 assert(end>0,'Invalid PAM')
 const header=pam.toString('ascii',0,end)
 return {width:Number(/^WIDTH (\d+)/m.exec(header)[1]),height:Number(/^HEIGHT (\d+)/m.exec(header)[1]),data:pam.subarray(end+7)}
}
let defaultSharp
try{defaultSharp=require('sharp')}catch(e){if(e.code!=='MODULE_NOT_FOUND')throw e}
async function decode(row,sharp=defaultSharp){
 const bytes=fs.readFileSync(row.file)
 if(row.sha256)assert.equal(sha(bytes),row.sha256,'SHA-256 mismatch for '+row.file)
 let image
 if(/\.rgba$/i.test(row.file))image={width:row.width,height:row.height,data:bytes}
 else if(sharp){
  const {data,info}=await sharp(bytes).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  image={data,width:info.width,height:info.height}
 }else image=decodeFFmpeg(bytes)
 const {data,width,height}=image
 if(row.width!=null)assert.equal(width,row.width)
 assert.equal(height,row.height)
 assert.equal(data.length,4*width*height)
 return image
}
function dual(base,second){
 const out=base.slice()
 for(const b of second.slice().sort((a,b)=>b.score-a.score))
  if(b.h<75&&!out.some(a=>iou(a,b)>=.36))out.push(b)
 return out
}
// Exact equality includes scores and order. Report pixel-decoder drift separately
// from score parity, so an ffmpeg fallback cannot silently claim a release replay.
function sameBoxes(a,b){
 return a.length===b.length&&a.every((v,i)=>{
  const x=box(v),y=box(b[i])
  return ['x','y','w','h','score'].every(k=>x[k]===y[k])
 })
}
async function batch({rows,split,packed}){
 const model=packed?require('./detector.cjs').createDetector(Buffer.from(packed)):null
 const Model=require('../../release/tiny-vision-5k-v25.3.js')
 const net=model?.compare?null:new Model(read('release/vision-5k-v25.bin'))
 const saved=split?JSON.parse(read('results/v25.3-'+split+'.json')).rows:null
 const base=[],trial=[]
 let changed=0,runMs=0
 for(const row of rows){
  const {data,width:w,height:h}=await decode(row)
  const start=performance.now()
  let a,b
  if(net){
   a=net.run(data,w,h)
   b=model?model.run(data,w,h):dual(a,net.run(data,w,h,{minHeight:32}))
  }else{
   const result=model.compare(data,w,h)
   a=result.base;b=result.boxes
  }
  runMs+=performance.now()-start
  base.push(score(row,a));trial.push(score(row,b))
  if(saved){
   const reference=saved[row.index]
   assert.equal(reference.id??Number(reference.key.slice(split.length)),row.id)
   if(!sameBoxes(a,reference.boxes))changed++
  }
 }
 return {base,trial,changed,runMs}
}
function worker(input){
 return new Promise((resolve,reject)=>{
  const w=new Worker(__filename,{workerData:input})
  w.once('message',resolve).once('error',reject)
  w.once('exit',code=>reject(Error('Worker ended without results, code '+code)))
 })
}
async function main(){
 const start=performance.now()
 const str={type:'string'}
 const {values:o}=parseArgs({options:{weights:str,split:str,manifest:str,images:str,jobs:str,dual:{type:'boolean'}}})
 assert(!!o.weights!==!!o.dual,'Choose --weights FILE or --dual')
 assert(!!o.split!==!!o.manifest,'Choose --split val8|check8|bgtest8 or --manifest FILE')
 if(o.split)assert(o.images,'--images JPEG_DIR is required for fixed splits')
 const rows=o.split?fixed(o.split,o.images):JSON.parse(fs.readFileSync(o.manifest))
 if(o.manifest)for(const row of rows)row.file=path.resolve(o.images||path.dirname(o.manifest),row.file)
 assert(rows.length&&rows.every(r=>r.id!=null&&Array.isArray(r.gt)&&Array.isArray(r.ignore)))
 assert.equal(new Set(rows.map(r=>String(r.id))).size,rows.length,'Duplicate image IDs')
 const original=read('release/vision-5k-v25.bin'),weights=o.dual?original:fs.readFileSync(o.weights)
 assert(weights.length>0&&weights.length<=5000,'Invalid packed size')
 const jobs=Math.min(Number(o.jobs??1),rows.length)
 assert(Number.isInteger(jobs)&&jobs>0,'--jobs must be a positive integer')
 if(defaultSharp){defaultSharp.concurrency(1);defaultSharp.cache(false)}
 const raw=rows.filter(r=>/\.rgba$/i.test(r.file)).length
 rows.forEach((r,i)=>{r.index=i})
 const piece=i=>({rows:rows.slice(Math.floor(i*rows.length/jobs),Math.floor((i+1)*rows.length/jobs)),
  split:o.split,packed:o.dual?null:weights})
 const parts=jobs===1?[await batch(piece(0))]:await Promise.all(Array.from({length:jobs},(_,i)=>worker(piece(i))))
 const base=parts.flatMap(p=>p.base),trial=parts.flatMap(p=>p.trial)
 const changed=parts.reduce((n,p)=>n+p.changed,0),runMs=parts.reduce((n,p)=>n+p.runMs,0)
 const result=paired(base,trial)
 const expected={val8:[388,128],check8:[550,191],bgtest8:[0,83]}[o.split]
 const referenceCountsMatch=expected?result.baseline.tp===expected[0]&&result.baseline.fp===expected[1]:null
 const settings={split:o.split||'manifest',mode:o.dual?'dual':'packed',packedBytes:weights.length,
  sha256:sha(weights),baselineSHA256:sha(original),manifestSHA256:o.manifest?sha(fs.readFileSync(o.manifest)):null,
  rawImages:raw,decoder:raw===rows.length?'rgba':defaultSharp?'sharp '+defaultSharp.versions.sharp:'ffmpeg',
  iou:.5,wideLimit,referenceCountsMatch,baselineChangedImages:o.split?changed:null}
 const timing={jobs,elapsedMs:Math.round(performance.now()-start),meanPairMs:Math.round(runMs/rows.length*100)/100}
 console.log(JSON.stringify({settings,timing,...result},null,2))
}
module.exports={score,summarize,paired,fixed,decode,dual,sameBoxes}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(result=>parentPort.postMessage(result))
}
