// Evaluate both frozen files on exactly the same pixels. Reuse only the
// identical CNN output and measurements, never a score or a decision.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {digest,original}=require('../wide26/trace.cjs')
const {decode,paired}=require('../wide26/eval.cjs')
const {createGrid}=require('../direct32/grid.cjs')
const {auxiliary}=require('../focus33/views.cjs')
const {createProbe}=require('./probe.cjs')
const {unpack,decide}=require('./detector.cjs')
const {measure,summarize,inputs}=require('./eval.cjs')
const names=['single','refine']
const bytes=names.map(k=>fs.readFileSync(path.join(__dirname,'vision-'+k+'.bin')))
function both(){
 const nets=bytes.map(unpack)
 assert.deepEqual(nets[0].body,nets[1].body)
 assert.deepEqual(nets.map(n=>n.c.aux),[0,1])
 const grid=createGrid([nets[0].body]),more=auxiliary(3),probe=createProbe()
 return (p,w,h)=>{
  const g=grid.run(p,w,h),views=more(p,w,h),at=probe(p,w,h),cache=new Map()
  function local(b){
   if(!cache.has(b))cache.set(b,at(b))
   return cache.get(b)
  }
  return nets.map(({params,c})=>decide(g,c.aux?views:[[],[]],w,h,local,params,c))
 }
}
async function batch(rows){
 const sharp=require('sharp')
 sharp.cache(false);sharp.concurrency(1)
 const run=both(),results=[]
 for(const row of rows){
  const {data,width,height}=await decode(row,sharp)
  results.push(run(data,width,height).map(out=>measure(row,out)))
 }
 return results
}
function evaluate(rows){
 const a=rows.map(r=>r[0]),b=rows.map(r=>r[1])
 const {deltaF1Points,paired95Points}=paired(a.map(r=>r.trial),b.map(r=>r.trial))
 return {single:summarize(a),refine:summarize(b),refineVsSingle:{deltaF1Points,paired95Points}}
}
async function main(){
 const [root,output,jobsArg='6',only]=process.argv.slice(2),jobs=Number(jobsArg)
 assert(!only||only==='combined')
 assert(Number.isInteger(jobs)&&jobs>=1&&jobs<=32)
 const sources={combined:{split:'combined',images:root},bgtest8:{split:'bgtest8',images:path.join(root,'bgtest8')},
  confirm:{manifest:path.join(root,'confirm.json')},extra:{manifest:path.join(root,'tail/extra.json')}}
 const all=[],ranges={}
 for(const [key,opt] of Object.entries(sources)){
  if(only&&key!==only)continue
  const {rows,manifestSHA256}=inputs(opt)
  ranges[key]=[all.length,all.length+rows.length,manifestSHA256]
  all.push(...rows)
 }
 assert.equal(new Set(all.map(r=>r.id)).size,all.length)
 assert.equal(all.length,only?500:1137)
 const out=Array(all.length)
 const tasks=Array.from({length:jobs},(_,i)=>new Promise((resolve,reject)=>{
  const w=new Worker(__filename,{workerData:all.filter((_,j)=>j%jobs===i)})
  w.on('message',results=>{
   results.forEach((r,j)=>out[i+j*jobs]=r)
   console.error(new Date().toISOString(),'finished worker',i)
   resolve()
  }).on('error',reject).on('exit',code=>{if(code)reject(Error('worker failed '+code))})
 }))
 await Promise.all(tasks)
 assert.deepEqual(out.map(r=>r[0].id),all.map(r=>r.id))
 const models=Object.fromEntries(names.map((name,i)=>[name,{sha256:digest(bytes[i]),bytes:bytes[i].length}]))
 for(const [key,[first,last,manifestSHA256]] of Object.entries(ranges)){
  const rows=out.slice(first,last),summary=evaluate(rows)
  if(key==='combined')summary.splits=Object.fromEntries(['val8','check8'].map(
   k=>[k,evaluate(rows.filter(r=>r[0].split===k))]))
  for(const name of names){
   if(summary[name].drift)assert.equal(summary[name].drift.countChanges,0)
   assert.deepEqual(summary[name].baseline,summary.single.baseline)
  }
  const settings={split:key,models,manifestSHA256,release:digest(original),iou:.5,jobs,
   decoder:'sharp '+require('sharp').versions.sharp,node:process.version}
  fs.writeFileSync(path.join(output,key+'.json'),JSON.stringify({settings,...summary},null,2)+'\n',{flag:'wx'})
 }
}
module.exports={both,evaluate}
if(require.main===module){
 if(isMainThread)main().catch(e=>{console.error(e);process.exitCode=1})
 else batch(workerData).then(rows=>parentPort.postMessage(rows))
}
