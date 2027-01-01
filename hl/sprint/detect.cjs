// node hl/sprint/detect.cjs [--threads 1|8] [--compare] photo.jpg ...
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {parseArgs}=require('node:util'),sharp=require('sharp')
const {values,positionals}=parseArgs({
 options:{threads:{type:'string',default:'1'},compare:{type:'boolean',default:false}},
 allowPositionals:true
})
const threads=Number(values.threads)
if(![1,8].includes(threads)||!positionals.length)
 throw Error('Usage: node hl/sprint/detect.cjs [--threads 1|8] [--compare] photo.jpg ...')
const bytes=fs.readFileSync(path.join(__dirname,'../../release/vision-5k-v26.bin'))
function create(Model,api){
 const model=new Model(bytes)
 const apiName=model.kernels?.native?.name??(model.kernels?'wasm':'js')
 const pool=api.createPool(bytes,{threads,model,onError:e=>console.error(e.message)})
 return {close:pool.close,async detect(data,w,h){
  const start=process.hrtime.bigint()
  const boxes=await pool.run(data,w,h)
  return {backend:apiName,elapsedMs:Number(process.hrtime.bigint()-start)/1e6,boxes}
 }}
}
async function main(){
 const current=create(require('./tiny-vision-5k-v26.4.js'),require('./photo-pool.cjs'))
 const old=values.compare?create(require('../../release/tiny-vision-5k-v26.2.js'),require('../../photo-pool.cjs')):null
 try{
  for(const file of positionals){
   const {data,info:{width,height}}=await sharp(file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   const result=await current.detect(data,width,height)
   if(old){
    const reference=await old.detect(data,width,height)
    assert.deepEqual(result.boxes,reference.boxes,'Mismatch: '+file)
    result.identicalToV262=true
    result.v262Ms=reference.elapsedMs
   }
   console.log(JSON.stringify({file,width,height,threads,...result}))
  }
 }finally{
  await Promise.all([current.close(),old?.close()])
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
