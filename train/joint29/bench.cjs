// node train/joint29/bench.cjs data/dev.json MODEL [15]
// Rotate the three CPU detectors on identical pixels. Exclude file IO,
// decoding, initialization and parity checks from all inference timings.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const assert=require('node:assert/strict'),sharp=require('sharp')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const power=require('../power28/detector.cjs')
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
 assert(Number.isInteger(n)&&n>=3&&n<=rows.length,'Invalid sample count')
 const sparse=fs.readFileSync(path.resolve(__dirname,'../power28/vision-sparse.bin'))
 const data=fs.readFileSync(model)
 assert(data.length>0&&data.length<=5000,'Invalid packed size')
 const variants={standard:new Release(original),joint29:createDetector(data),sparse28:power.createDetector(sparse)}
 const names=Object.keys(variants),ms=Object.fromEntries(names.map(k=>[k,[]]))
 const sha256={standard:digest(original),joint29:digest(data),sparse28:digest(sparse)}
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
  const {boxes}=variants.joint29.compare(p,w,h)
  assert(sameBoxes(out.joint29,boxes),'Joint run/compare parity failed at '+row.id)
  const check=variants.sparse28.compare(p,w,h)
  assert(sameBoxes(out.sparse28,check.boxes),'Sparse run/compare parity failed at '+row.id)
  assert(sameBoxes(out.standard,check.base),'Release parity failed at '+row.id)
 }
 const milliseconds=Object.fromEntries(names.map(k=>[k,stats(ms[k])]))
 const ratio=k=>milliseconds[k].median/milliseconds.standard.median
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sharp:sharp.versions.sharp,
  images:n,warmup:1,parity:true,sha256,manifestSHA256:digest(source),packedBytes:data.length,milliseconds,
  medianRatioToStandard:{joint29:ratio('joint29'),sparse28:ratio('sparse28')}},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
