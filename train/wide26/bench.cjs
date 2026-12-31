// End-to-end times for single photo detections, excluding file IO and decode.
// Verify that sharing and replay preserve all outputs, not only hit counts.
'use strict'
const fs=require('node:fs'),os=require('node:os'),assert=require('node:assert/strict')
const {Model,original,digest}=require('./trace.cjs')
const {createDetector,unpack,select}=require('./detector.cjs')
const {load}=require('./replay.cjs')
const {decode,sameBoxes}=require('./eval.cjs')
async function run(){
 const [manifest,folder,model,n='12']=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert(rows.length===617&&+n>=2&&+n<=rows.length)
 const data=fs.readFileSync(model),cfg=unpack(data)
 const simple=new Model(original),shared=createDetector(data),plain=createDetector(data,{share:false})
 const time={standard:[],shared:[],plain:[]}
 for(let i=-1;i<n;i++){
  const row=rows[i<0?rows.length-1:Math.floor(i*rows.length/n)]
  const cached=load(folder,row,cfg)
  const {data:p,width:w,height:h}=await decode(row)
  const tests={standard:()=>simple.run(p,w,h),shared:()=>shared.compare(p,w,h),plain:()=>plain.compare(p,w,h)}
  const out={}
  const keys=Object.keys(tests)
  for(let j=0;j<3;j++){
   const k=keys[(i+3+j)%3]
   const t=performance.now()
   out[k]=tests[k]()
   if(i>=0)time[k].push(performance.now()-t)
  }
  assert(sameBoxes(out.standard,cached.base),'Cached baseline '+row.id)
  assert(sameBoxes(out.standard,out.shared.base),'Online baseline '+row.id)
  assert(sameBoxes(out.shared.boxes,out.plain.boxes),'Sharing '+row.id)
  assert(sameBoxes(out.shared.boxes,select(cached.ranked,cfg)),'Replay '+row.id)
 }
 const timings={}
 for(const [k,t] of Object.entries(time)){
  t.sort((a,b)=>a-b)
  timings[k]={mean:t.reduce((a,b)=>a+b,0)/t.length,median:(t[Math.floor((t.length-1)/2)]+t[Math.floor(t.length/2)])/2}
 }
 console.log(JSON.stringify({cpu:os.cpus()[0].model,node:process.version,sha256:digest(data),images:+n,
  warmup:1,parity:true,milliseconds:timings},null,2))
}
if(require.main===module)run().catch(e=>{console.error(e);process.exitCode=1})
