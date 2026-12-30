// Training-only export for v12's second-pass person classifier.
// Run after python corpus/shibuya.py DIR. No evaluation labels are needed.
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const assert=require('node:assert/strict')
const [root,dest]=process.argv.slice(2)
if(!dest)throw Error('Expected a Shibuya dataset directory and an output JSON file')
const read=name=>fs.readFileSync(name,'utf8')
const labels=JSON.parse(read(path.join(root,'instances_train.json')))
const {TinyVision,iou,scan}=Function('module',read('release/tiny-vision-5k-v12.js')+`
const sample=detailSamples
let event
detailSamples=(ctx,scans,config,visit)=>{
 event.base=ctx.base
 sample(ctx,scans,config,(b,f)=>{
  event.weak.push({b,f})
  visit(b,f)
 })
 event.strong=ctx.base.map(b=>{
  const other={...ctx,base:ctx.base.filter(e=>e!==b)}
  return {b,f:detailFeatures(ctx.p,ctx.w,ctx.h,b,5,other)}
 })
}
return {TinyVision,iou,scan(net,p,w,h){
 event={base:[],weak:[],strong:[]}
 event.boxes=net.run(p,w,h,{masks:false})
 return event
}}`)()
const net=new TinyVision(fs.readFileSync('release/vision-5k-v12.bin'))

function match(gt,boxes){
 const seen=new Set()
 for(const b of boxes){
  let j=-1,best=.5
  gt.forEach((g,i)=>{
   const ov=iou(b,g)
   if(!seen.has(i)&&ov>=best){j=i;best=ov}
  })
  if(j>=0)seen.add(j)
 }
 return seen
}

function collect(image,event){
 const select=rows=>rows.filter(r=>r.image_id===image.id).map(({bbox:[x,y,w,h]})=>({x,y,w,h}))
 const gt=select(labels.annotations),ignore=select(labels.ignore_regions)
 const seen=match(gt,event.base)
 const examples=({b,f},strong)=>{
  // Keep confirmed positives inside crowds. Avoid treating ambiguous crowd
  // patches as negatives if at least half the candidate lies in an ignore zone.
  const hit=gt.some((g,i)=>(strong||!seen.has(i))&&iou(b,g)>=.5)
  const skip=!hit&&ignore.some(g=>{
   const ov=iou(b,g)
   return ov*(g.w*g.h+b.w*b.h)/(1+ov)>=b.w*b.h*.5
  })
  assert.equal(f.length,611)
  assert.ok(f.every(Number.isFinite))
  const values=f.slice()
  values.splice(51,0,+strong)
  return {f:values.map(x=>Math.round(x*1e5)/1e5),y:skip?-1:Number(hit)}
 }
 return {id:image.file_name,persons:gt.length,hits:[...match(gt,event.boxes)].map(i=>i+1),
  data:event.weak.map(e=>examples(e,false)),strong:event.strong.map(e=>examples(e,true))}
}

async function main(){
 sharp.cache(false);sharp.concurrency(1)
 const rows=[]
 for(const image of labels.images){
  const {data,info}=await sharp(path.join(root,image.file_name)).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert.deepEqual([info.width,info.height],[image.width,image.height])
  const row=collect(image,scan(net,data,info.width,info.height))
  rows.push(row)
  console.log(row.id,row.hits.length,'/',row.persons)
 }
 fs.writeFileSync(dest,JSON.stringify(rows))
}
main().catch(e=>{console.error(e);process.exitCode=1})
