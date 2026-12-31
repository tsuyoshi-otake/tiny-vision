// node train/tail27/bench.cjs dev.json MODEL [18]
// Single-thread, one warmup, then alternating first runner. File IO, image
// decode and the additional parity check are excluded from both timings.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os'),assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const {decode,sameBoxes}=require('../wide26/eval.cjs')
const Model=require('../../release/tiny-vision-5k-v25.3.js')
const {createDetector}=require('./detector.cjs')
const sha=b=>createHash('sha256').update(b).digest('hex')
function stats(t){
 t.sort((a,b)=>a-b)
 const n=t.length
 return {mean:t.reduce((a,b)=>a+b,0)/n,median:(t[Math.floor((n-1)/2)]+t[Math.floor(n/2)])/2}
}
async function main(){
 const [manifest,model,count='18']=process.argv.slice(2),n=Number(count)
 assert(manifest&&model,'Expected dev.json MODEL [sample count]')
 const source=fs.readFileSync(manifest),rows=JSON.parse(source)
 assert(Number.isInteger(n)&&n>=2&&n<=rows.length,'Invalid sample count')
 const data=fs.readFileSync(model)
 assert(data.length>0&&data.length<=5000,'Invalid packed size')
 const original=fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v25.bin'))
 const standard=new Model(original),candidate=createDetector(data)
 const time={standard:[],candidate:[]}
 for(let i=-1;i<n;i++){
  const row=rows[i<0?rows.length-1:Math.floor(i*rows.length/n)]
  const {data:p,width:w,height:h}=await decode({...row,file:path.resolve(path.dirname(manifest),row.file)})
  const order=i%2?['candidate','standard']:['standard','candidate']
  const out={}
  for(const k of order){
   const detector=k==='standard'?standard:candidate
   const start=performance.now()
   out[k]=detector.run(p,w,h)
   if(i>=0)time[k].push(performance.now()-start)
  }
  const {base,boxes}=candidate.compare(p,w,h)
  assert(sameBoxes(out.standard,base),'Baseline parity failed at '+row.id)
  assert(sameBoxes(out.candidate,boxes),'Candidate parity failed at '+row.id)
 }
 const milliseconds={standard:stats(time.standard),candidate:stats(time.candidate)}
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sha256:sha(data),packedBytes:data.length,
  baselineSHA256:sha(original),manifestSHA256:sha(source),images:n,warmup:1,parity:true,milliseconds,
  medianRatio:milliseconds.candidate.median/milliseconds.standard.median},null,2))
}
if(require.main===module)main().catch(e=>{console.error(e);process.exitCode=1})
