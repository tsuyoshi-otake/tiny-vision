// node train/power28/bench.cjs data/dev.json [20]
// Rotate the four CPU detectors on identical pixels. Exclude file IO,
// decoding, initialization and parity checks from all inference timings.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os')
const assert=require('node:assert/strict'),sharp=require('sharp')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const {original,digest}=require('../wide26/trace.cjs')
const Release=require('../../release/tiny-vision-5k-v25.3.js')
const tail=require('../tail27/detector.cjs')
const {createDetector}=require('./detector.cjs')

function stats(ms){
 const n=ms.length
 ms.sort((a,b)=>a-b)
 return {mean:ms.reduce((a,b)=>a+b,0)/n,median:(ms[Math.floor((n-1)/2)]+ms[Math.floor(n/2)])/2}
}
async function main(){
 const [manifest,count='20']=process.argv.slice(2),n=Number(count)
 assert(manifest,'Expected dev.json [sample count]')
 const source=fs.readFileSync(manifest),rows=JSON.parse(source)
 assert(Number.isInteger(n)&&n>=3&&n<=rows.length,'Invalid sample count')
 const read=name=>fs.readFileSync(path.resolve(__dirname,name))
 const prev=read('../tail27/vision-tail.bin'),data=read('vision-power.bin'),sparse=read('vision-sparse.bin')
 assert(data.length===5000&&sparse.length===5000,'Invalid packed size')
 const variants={standard:new Release(original),tail27:tail.createDetector(prev),power28:createDetector(data),sparse28:createDetector(sparse)}
 const names=Object.keys(variants),ms=Object.fromEntries(names.map(k=>[k,[]]))
 const sha256={standard:digest(original),tail27:digest(prev),power28:digest(data),sparse28:digest(sparse)}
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
  for(const name of ['power28','sparse28']){
   const {base,boxes}=variants[name].compare(p,w,h)
   assert(sameBoxes(out.standard,base),'Release parity failed at '+row.id)
   assert(sameBoxes(out[name],boxes),'Candidate parity failed at '+row.id)
  }
 }
 const milliseconds=Object.fromEntries(names.map(k=>[k,stats(ms[k])]))
 const ratio=k=>milliseconds[k].median/milliseconds.standard.median
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sharp:sharp.versions.sharp,
  images:n,warmup:1,parity:true,sha256,manifestSHA256:digest(source),packedBytes:data.length,milliseconds,
  medianRatioToStandard:{power:ratio('power28'),sparse:ratio('sparse28')}},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
