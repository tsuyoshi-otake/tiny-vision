// Node CPU scheduler for standard photos. One request at a time per pool.
// Close after the last photo. No pixels or results are cached between calls.
'use strict'
const {Worker,isMainThread,workerData,parentPort}=require('node:worker_threads')
const {availableParallelism,totalmem}=require('node:os')
const Model=require('./release/tiny-vision-5k-v26.2.js')

function createPool(bytes,{threads=Math.min(availableParallelism(),totalmem()<4*2**30?1:totalmem()<8*2**30?4:8),
                          model=new Model(bytes),onError}={}){
 const workers=new Map()
 let active=false,closed=false
 function send(job){
  return new Promise((resolve,reject)=>{
   const key=job.view
   let worker=workers.get(key)
   if(!worker){
    worker=new Worker(__filename,{workerData:{bytes,threads}})
    workers.set(key,worker)
   }
   const timer=setTimeout(()=>fail(Error('Photo worker timed out')),30000)
   function cleanup(){
    clearTimeout(timer)
    worker.off('message',done)
    worker.off('error',fail)
    worker.off('exit',exit)
   }
   function done({value,errors}){
    cleanup()
    if(onError)for(const message of errors)onError(Error(message))
    resolve(value)
   }
   function fail(e){
    cleanup()
    workers.delete(key)
    worker.terminate()
    if(onError)onError(e)
    reject(e)
   }
   function exit(code){fail(Error('Photo worker exited '+code))}
   worker.once('message',done)
   worker.once('error',fail)
   worker.once('exit',exit)
   try{worker.postMessage(job)}catch(e){fail(e)}
  })
 }
 return {
  async run(data,width,height){
   if(active||closed)throw Error('Photo pool unavailable')
   active=true
   try{return await model.photoJob({data,width,height},send,threads)}
   finally{active=false}
  },
  async close(){
   closed=true
   await Promise.all([...workers.values()].map(w=>w.terminate()))
   workers.clear()
  },
  send
 }
}
if(!isMainThread&&require.main===module){
 const {bytes,threads}=workerData,model=new Model(bytes)
 const errors=[]
 const {send}=createPool(bytes,{threads,model,onError:e=>errors.push(e.message)})
 parentPort.on('message',async({frame,view,secondHeight})=>{
  const value=await model.photoJob(frame,send,threads,view,secondHeight)
  parentPort.postMessage({value,errors:errors.splice(0)})
 })
}
module.exports={createPool}
