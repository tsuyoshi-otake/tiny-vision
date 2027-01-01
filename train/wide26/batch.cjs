// Run per-photo jobs, bounded in memory. Only the training cache and dev
// proposal files go here. A frozen evaluation has its own reader in eval.cjs.
'use strict'
const {Worker,isMainThread,workerData}=require('node:worker_threads')
const path=require('node:path'),fs=require('node:fs')
const assert=require('node:assert/strict')
const {digest}=require('./trace.cjs')
async function batch(script,make){
 if(isMainThread){
  const [manifest,folder,jobs='4',...args]=process.argv.slice(2)
  assert(manifest&&folder&&Number.isInteger(+jobs)&&+jobs>0&&+jobs<=32)
  fs.mkdirSync(folder,{recursive:true})
  const rows=JSON.parse(fs.readFileSync(manifest))
  assert(rows.length&&rows.every(r=>Number.isSafeInteger(r.id)&&r.sha256))
  assert(new Set(rows.map(r=>r.id)).size===rows.length)
  await Promise.all(Array.from({length:+jobs},(_,start)=>new Promise((ok,fail)=>{
   const worker=new Worker(script,{workerData:{rows:rows.filter((_,i)=>i%jobs===start),folder,start,args}})
   worker.on('error',fail).on('exit',code=>code?fail(Error('worker '+start+' exit '+code)):ok())
  })))
  console.log('completed',rows.length,'images')
 }else{
  const {rows,folder,start,args}=workerData,compute=make(...args)
  const sharp=require('sharp')
  sharp.cache(false);sharp.concurrency(1)
  let done=0
  for(const row of rows){
   const dest=path.join(folder,row.id+'.bin')
   if(fs.existsSync(dest))throw Error('Use an empty output directory: '+dest)
   const jpg=fs.readFileSync(row.file)
   assert.equal(digest(jpg),row.sha256)
   const {data,info}=await sharp(jpg).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   assert(info.width===row.width&&info.height===row.height)
   const output=await compute(row,data)
   fs.writeFileSync(dest+'.part',output)
   fs.renameSync(dest+'.part',dest)
   if(++done%25===0&&start===0)console.log(new Date().toISOString(),done,'/',rows.length,'in worker 0')
  }
 }
}
module.exports={batch}
