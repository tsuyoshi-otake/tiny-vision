// Optional Node-only transport. The engine only reads its input.
// Copy once on first dispatch per run, not once per worker. Frames that
// finish locally allocate no shared memory. No snapshot survives in the pool.
'use strict'
const {createPool:plain}=require('./photo-pool.cjs')
const Model=require('./tiny-vision-5k-v26.5.js')
function createPool(bytes,{model=new Model(bytes),...options}={}){
 const driver={
  photoJob(frame,send,threads){
   const {data}=frame
   if(threads<4||typeof SharedArrayBuffer!=='function'||
      !(data instanceof Uint8Array||data instanceof Uint8ClampedArray))
    return model.photoJob(frame,send,threads)
   let pixels
   function dispatch(job){
    if(job.frame.data!==data)return send(job)
    if(!pixels){
     pixels=new Uint8Array(new SharedArrayBuffer(data.byteLength))
     pixels.set(data)
    }
    return send({...job,frame:{...job.frame,data:pixels}})
   }
   return model.photoJob(frame,dispatch,threads)
  }
 }
 return plain(bytes,{...options,model:driver})
}
module.exports={createPool}
