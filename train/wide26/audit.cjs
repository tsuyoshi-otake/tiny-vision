// Replay only the unmodified public model. Check whether exact-value drift
// against the published arrays changes any per-photo match counts.
'use strict'
const path=require('node:path'),assert=require('node:assert/strict')
const {isDeepStrictEqual}=require('node:util')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {fixed,decode,score,sameBoxes}=require('./eval.cjs')
const {original,instrument}=require('./trace.cjs')
const Model=require('../../release/tiny-vision-5k-v25.3.js')
async function check({dir,split,start,jobs}){
 const net=new Model(original),traced=instrument(),saved=require('../../results/v25.3-'+split+'.json').rows
 const rows=fixed(split,path.join(dir,split)),diffs=[]
 for(let i=start;i<rows.length;i+=jobs){
  const row=rows[i],ref=saved[i].boxes.map(b=>Array.isArray(b)?b:[b.x,b.y,b.w,b.h,b.score])
  const {data,width,height}=await decode(row)
  const direct=net.run(data,width,height)
  if(sameBoxes(direct,ref))continue
  const primary=traced.run(data,width,height,{threshold:-10},()=>{}).filter(b=>b.score>=.7)
  assert(sameBoxes(direct,primary),'Trace disagrees at '+row.id)
  const sameLength=direct.length===ref.length
  let xywh=null,confidence=null
  if(sameLength){
   xywh=0;confidence=0
   direct.forEach((b,j)=>{
    for(const [k,key] of ['x','y','w','h'].entries())xywh=Math.max(xywh,Math.abs(b[key]-ref[j][k]))
    confidence=Math.max(confidence,Math.abs(b.score-ref[j][4]))
   })
  }
  diffs.push({id:row.id,sameLength,xywh,confidence,
   equalCounts:isDeepStrictEqual(score(row,direct),score(row,ref))})
 }
 return diffs
}
async function main(){
 const dir=process.argv[2],jobs=Number(process.argv[3]||3),out={}
 assert(dir&&Number.isInteger(jobs)&&jobs>0&&jobs<=32)
 const selected=process.argv[4]
 for(const split of selected?[selected]:['val8','check8','bgtest8']){
  const list=await Promise.all(Array.from({length:jobs},(_,start)=>new Promise((resolve,reject)=>{
   const w=new Worker(__filename,{workerData:{dir,split,start,jobs}})
   w.on('message',resolve).on('error',reject)
   w.on('exit',code=>reject(Error('No results. Worker exited with '+code)))
  })))
  const differences=list.flat().sort((a,b)=>a.id-b.id)
  out[split]={images:fixed(split).length,differences}
  console.error(split,differences.length,'changed,',differences.filter(b=>!b.equalCounts).length,'changed counts')
 }
 console.log(JSON.stringify(out,null,2))
}
if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
else check(workerData).then(rows=>parentPort.postMessage(rows))
