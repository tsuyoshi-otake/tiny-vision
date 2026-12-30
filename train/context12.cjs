// Run from the repo root after corpus/pose11.py --split dev11.
// node train/context12.cjs /tmp/context12.json
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const assert=require('node:assert/strict'),{createHash}=require('node:crypto')
const root=process.env.PEOPLE_ROOT||'/tmp/peopledata'
const read=f=>fs.readFileSync(f,'utf8')
const dest=process.argv[2]
if(!dest)throw Error('Expected an output JSON path')
const rows=JSON.parse(read(path.join(root,'pose11','dev11.json')))
// Verify the fixed ledger order before assigning folds by image.
assert.equal(createHash('sha256').update(rows.map(r=>r.id).join(',')).digest('hex'),
 '759804dab314459b43fd7019d47790f414599347477e3a241b9fda94ad3fc35b')
let state=20260713
for(let j=rows.length-1;j>0;j--){
 state=(Math.imul(state,1664525)+1013904223)>>>0
 const k=Math.floor(state/2**32*(j+1))
 ;[rows[k],rows[j]]=[rows[j],rows[k]]
}

// Instrument the frozen v11.1 module. The original context functions still
// generate, rank and suppress every candidate. Record them before suppression.
const {TinyVision,iou,extraFeatures,scan}=Function('module',[
 read('release/tiny-vision-3k-v11.js'),read('person/score.js'),`
const original=contextPeople
let inputs,groups
function tap(fn,kind){
 return (...args)=>{
  const boxes=fn(...args)
  groups[kind]=boxes.slice()
  return boxes
 }
}
zoomPeople=tap(zoomPeople,0)
borderPeople=tap(borderPeople,1)
companions=tap(companions,2)
contextPeople=(net,p,w,h,normal,wide,views,kept,cfg)=>{
 inputs={normal,wide,views,base:kept.filter(b=>b.score>=.7)}
 return original(net,p,w,h,normal,wide,views,kept,cfg)
}
return {TinyVision,iou,extraFeatures,scan(model,p,w,h){
 groups=[]
 inputs=null
 const boxes=model.run(p,w,h,{masks:false,extended:true})
 return {groups,boxes,...inputs}
}}`].join('\n'))()
const model=new TinyVision(fs.readFileSync('release/vision-3k-v11.bin'))

function collect(r,p){
 const {width:w,height:h,gt,ignore}=r
 const {base,normal,wide,views,groups,boxes}=scan(model,p,w,h)
 const seen=new Set()
 // Credit only targets not already matched by the original base detections.
 for(const b of base){
  let k=-1,best=.5
  gt.forEach((g,i)=>{
   const u=iou(b,g)
   if(u>=best&&!seen.has(i)){k=i;best=u}
  })
  if(k>=0)seen.add(k)
 }
 return groups.flatMap((group,kind)=>group.map(b=>{
  const hit=gt.some((g,i)=>!seen.has(i)&&iou(g,b)>=.5)
  const skip=!hit&&ignore.some(g=>iou(g,b)>=.5)
  const f=extraFeatures(b,kind,normal,wide,views,base,p,w,h)
  return {f,y:skip?-1:+hit,kind,kept:boxes.includes(b)}
 }))
}

async function main(){
 sharp.concurrency(1)
 sharp.cache(false)
 const output=[]
 for(const [j,r] of rows.entries()){
  const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer()
  output.push({id:r.id,fold:j%4,gt:r.gt.length,boxes:collect(r,p)})
  if(output.length%50===0)console.log(output.length,'images')
 }
 fs.writeFileSync(dest,JSON.stringify(output))
}
main().catch(err=>{console.error(err);process.exitCode=1})
