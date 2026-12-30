// Rebuild the detail training examples from the frozen photo detector.
// Run node train/detail12.cjs /tmp/detail12.json after corpus/pose11.py --split dev11.
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const assert=require('node:assert/strict'),{createHash}=require('node:crypto')
const root=process.env.PEOPLE_ROOT||'/tmp/peopledata'
const read=f=>fs.readFileSync(f,'utf8')
const dest=process.argv[2]
if(!dest)throw Error('Expected an output JSON path')
const rows=JSON.parse(read(path.join(root,'pose11','dev11.json')))
// Use exactly the same image order as train/context12.cjs.
assert.equal(createHash('sha256').update(rows.map(r=>r.id).join(',')).digest('hex'),
 '759804dab314459b43fd7019d47790f414599347477e3a241b9fda94ad3fc35b')
let state=20260713
for(let j=rows.length-1;j>0;j--){
 state=(Math.imul(state,1664525)+1013904223)>>>0
 const k=Math.floor(state/2**32*(j+1))
 ;[rows[k],rows[j]]=[rows[j],rows[k]]
}

// Capture pre-suppression groups and the raw border and zoom views. Keep
// v11.1's final output to reproduce the original image selection exactly.
const {TinyVision,scan}=Function('module',read('release/tiny-vision-3k-v11.js')+`
const original=contextPeople
let ctx,scans,groups
function tap(fn,kind){
 return (...args)=>{
  const boxes=fn(...args)
  if(typeof kind==='string')scans[kind]=boxes
  else groups[kind]=boxes.slice()
  return boxes
 }
}
zoomView=tap(zoomView,'zoom')
borderView=tap(borderView,'border')
zoomPeople=tap(zoomPeople,0)
borderPeople=tap(borderPeople,1)
companions=tap(companions,2)
contextPeople=(net,p,w,h,normal,wide,views,kept,cfg)=>{
 ctx={p,w,h,normal,wide,views,base:kept.filter(b=>b.score>=.7)}
 return original(net,p,w,h,normal,wide,views,kept,cfg)
}
return {TinyVision,scan(model,p,w,h){
 groups=[]
 scans={zoom:[],border:[]}
 ctx=null
 const boxes=model.run(p,w,h,{masks:false,extended:true})
 return ctx.normal.length||boxes.length?{ctx,scans,groups}:null
}}`)()
const model=new TinyVision(fs.readFileSync('release/vision-3k-v11.bin'))

// Apply the released context head without running the full detector again.
// Detail training includes eligible scenes with zero accepted detections.
const api=Function('module',read('release/tiny-vision-5k-v12.js')+
 ';return {TinyVision,iou,clipPerson,rankContext,detailView,detailSamples,detailFeatures}')()
const v12=new api.TinyVision(fs.readFileSync('release/vision-5k-v12.bin'))
const cfg=v12.coverage.subarray(23)
const head=cfg.subarray(42,110),config=cfg.subarray(737)

function collect(r,{ctx,scans,groups}){
 const {p,w,h,normal,wide,views,base}=ctx
 const extra=groups.flat(),border=groups[0].length,pair=border+groups[1].length
 api.rankContext(extra,border,pair,normal,wide,views,base,p,w,h,head)
 const accepted=[]
 for(const b of extra.sort((a,b)=>b.score-a.score)){
  if(b.score<.7||accepted.some(e=>api.iou(e,b)>cfg[8]/100))continue
  accepted.push(b)
 }
 ctx.base=base.concat(accepted).sort((a,b)=>b.score-a.score)
 const seen=new Set()
 for(const b of ctx.base){
  let k=-1,best=.5
  r.gt.forEach((g,i)=>{
   const u=api.iou(b,g)
   if(u>=best&&!seen.has(i)){k=i;best=u}
  })
  if(k>=0)seen.add(k)
 }
 scans.border=scans.border.filter(e=>{
  const b=api.clipPerson(e,w,h)
  return b.w>0&&b.h>0
 })
 scans.detail=api.detailView(v12.person,p,w,h,config)

 // Training has one extra indicator at index 51 for existing detections.
 // These examples use leave-one-out context and all targets as positives.
 function sample(b,f,strong){
  f.splice(51,0,+strong)
  const hit=r.gt.some((g,i)=>(strong||!seen.has(i))&&api.iou(b,g)>=.5)
  const skip=!strong&&!hit&&r.ignore.some(g=>api.iou(b,g)>=.5)
  return {f:f.map(v=>Math.round(1e5*v)/1e5),y:skip?-1:+hit}
 }
 const data=[]
 api.detailSamples(ctx,scans,config,(b,f)=>data.push(sample(b,f,false)))
 const strong=ctx.base.map(b=>{
  const other={...ctx,base:ctx.base.filter(e=>e!==b)}
  return sample(b,api.detailFeatures(p,w,h,b,5,other),true)
 })
 return {id:r.id,data,strong}
}

async function main(){
 sharp.concurrency(1)
 sharp.cache(false)
 const output=[]
 for(const [i,r] of rows.entries()){
  const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  const event=scan(model,p,r.width,r.height)
  if(event)output.push(collect(r,event))
  if((i+1)%50===0)console.log(i+1,'images')
 }
 const counts=['data','strong'].map(key=>output.reduce((n,r)=>n+r[key].length,0))
 assert.deepEqual([output.length,...counts],[601,3912,1146])
 // Python's compact JSON writer used scientific notation below 0.0001.
 const json=JSON.stringify(output).replace(/(?<!\d)0\.0000([1-9])(?=[,\]])/g,'$1e-05')
 fs.writeFileSync(dest,json)
}
main().catch(err=>{console.error(err);process.exitCode=1})
