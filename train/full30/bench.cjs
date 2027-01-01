// node train/full30/bench.cjs data/dev.json train/full30/vision-full.bin [15]
// Rotate order on the same pixels. Exclude the warm-up, initialization,
// image decoding and the run/compare consistency check from all timings.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const assert=require('node:assert/strict'),sharp=require('sharp')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const joint=require('../joint29/detector.cjs')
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
 const previous=fs.readFileSync(path.resolve(__dirname,'../joint29/vision-joint.bin'))
 const data=fs.readFileSync(model)
 assert(data.length>0&&data.length<=5000,'Invalid packed size')
 const variants={standard:new Release(original),joint29:joint.createDetector(previous),full30:createDetector(data)}
 const names=Object.keys(variants),ms=Object.fromEntries(names.map(k=>[k,[]]))
 const sha256={standard:digest(original),joint29:digest(previous),full30:digest(data)}
 sharp.concurrency(1);sharp.cache(false)
 for(let i=-1;i<n;i++){
  const row=rows[i<0?rows.length-1:Math.floor(i*rows.length/n)]
  const {data:p,width:w,height:h}=await decode({...row,file:path.resolve(path.dirname(manifest),row.file)},sharp)
  const out={}
  for(let j=0;j<names.length;j++){
   const name=names[(i+j+names.length)%names.length]
   const start=performance.now()
   out[name]=variants[name].run(p,w,h)
   const elapsed=performance.now()-start
   if(i>=0)ms[name].push(elapsed)
  }
  for(const name of ['joint29','full30']){
   assert(sameBoxes(out[name],variants[name].compare(p,w,h).boxes),name+' run/compare mismatch at '+row.id)
  }
 }
 const milliseconds=Object.fromEntries(names.map(k=>[k,stats(ms[k])]))
 const ratio=k=>milliseconds[k].median/milliseconds.standard.median
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sharp:sharp.versions.sharp,
  images:n,warmup:1,parity:true,sha256,manifestSHA256:digest(source),packedBytes:data.length,milliseconds,
  medianRatioToStandard:{joint29:ratio('joint29'),full30:ratio('full30')}},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
