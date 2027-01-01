// node train/refine34/bench.cjs data/dev.json train/refine34/vision-refine.bin [15]
// Alternate order on identical pixels. Exclude warm-up, initialization,
// image reading and decoding, and the diagnostic parity call.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const assert=require('node:assert/strict'),sharp=require('sharp')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const {createDetector}=require('./detector.cjs')

function stats(ms){
 const n=ms.length
 ms.sort((a,b)=>a-b)
 return {mean:ms.reduce((a,b)=>a+b,0)/n,median:(ms[Math.floor((n-1)/2)]+ms[Math.floor(n/2)])/2}
}
async function main(){
 const [manifest,model,count='15']=process.argv.slice(2),n=Number(count)
 assert(manifest&&model,'Expected dev.json MODEL [sample count]')
 const source=fs.readFileSync(manifest),rows=JSON.parse(source)
 assert(Number.isInteger(n)&&n>=3&&n<rows.length,'Need at least three samples and a separate warm-up image')
 const data=fs.readFileSync(model)
 assert(data.length>0&&data.length<=5000)
 const variants={standard:new Release(original),refine34:createDetector(data)}
 const ms={standard:[],refine34:[]},sha256={standard:digest(original),refine34:digest(data)}
 sharp.concurrency(1);sharp.cache(false)
 for(let i=-1;i<n;i++){
  const row=rows[i<0?rows.length-1:Math.floor(i*rows.length/n)]
  const {data:p,width:w,height:h}=await decode({...row,file:path.resolve(path.dirname(manifest),row.file)},sharp)
  const out={}
  for(const name of i%2?['refine34','standard']:['standard','refine34']){
   const start=performance.now()
   out[name]=variants[name].run(p,w,h)
   const elapsed=performance.now()-start
   if(i>=0)ms[name].push(elapsed)
  }
  const {base,boxes}=variants.refine34.compare(p,w,h)
  assert(sameBoxes(base,out.standard),'Independent release mismatch at '+row.id)
  assert(sameBoxes(out.refine34,boxes),'run/compare mismatch at '+row.id)
 }
 const milliseconds={standard:stats(ms.standard),refine34:stats(ms.refine34)}
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sharp:sharp.versions.sharp,
  images:n,warmup:1,parity:true,sha256,manifestSHA256:digest(source),
  packedBytes:data.length,milliseconds,
  medianRatioToStandard:{refine34:milliseconds.refine34.median/milliseconds.standard.median}},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
