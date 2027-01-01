// Verify that Node inference reproduces the Python development search exactly.
'use strict'
const {createHybrid}=require('./hybrid.cjs')
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const assert=require('node:assert/strict')
const search=require('./results/search.json')
function iou(b,[x,y,w,h]){
 const i=Math.max(0,Math.min(b.x+b.w,x+w)-Math.max(b.x,x))*Math.max(0,Math.min(b.y+b.h,y+h)-Math.max(b.y,y))
 return i/(b.w*b.h+w*h-i)
}
async function check(mode,labels,source){
 const engine=createHybrid({mode})
 let tp=0,fp=0,fn=0,ignored=0,cells=0,scans=0,checked=0
 try{
  for(const g of labels){
   const p=await sharp(path.join(source,'data',String(g.id).padStart(12,'0')+'.jpg')).toColourspace('srgb').ensureAlpha().raw().toBuffer()
   const boxes=await engine.run(p,g.width,g.height)
   const stats=engine.lastStats
   cells+=stats.cells;scans+=stats.scans;checked+=stats.checked
   assert.equal(stats.localScans,4*stats.checked)
   if(mode==='local')assert.equal(stats.localScans,stats.scans)
   if(mode==='coarse')assert.equal(stats.proposed,0)
   const list=g.gt.slice()
   for(const b of boxes){
    let k=-1,max=.5
    list.forEach((a,i)=>{const q=iou(b,a);if(q>=max){max=q;k=i}})
    if(k!==-1){list.splice(k,1);tp++}
    else if(g.ignore.some(a=>iou(b,a)>=.5))ignored++
    else fp++
   }
   fn+=list.length
  }
 }finally{await engine.close()}
 const record={tp,fp,fn,ignored,f1:2*tp/(2*tp+fp+fn),checked,cells,scans}
 const expected=search.trials[search.selected[mode]].best
 for(const key of ['tp','fp','fn','f1'])assert.equal(record[key],expected[key],mode+' '+key+' got '+record[key]+' expected '+expected[key])
 return record
}
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 const engine=createHybrid(),p=Buffer.alloc(4*32*32)
 await assert.rejects(engine.run(p,641,32),RangeError)
 await assert.rejects(engine.run(p,32,31),RangeError)
 const pending=engine.run(p,32,32)
 await assert.rejects(engine.run(p,32,32),/one frame/)
 assert.deepEqual(await pending,[])
 assert.deepEqual(await engine.run(new Uint8ClampedArray(4),1,1),[])
 await engine.close();await engine.close()
 await assert.rejects(engine.run(p,32,32),/open detector/)
 const source=process.argv[2],labels=JSON.parse(fs.readFileSync(path.join(source,'labels.json'))).filter((_,i)=>i%10===0)
 assert.equal(labels.length,180)
 const output={photos:180,people:labels.reduce((n,g)=>n+g.gt.length,0),selected:search.defaultMode}
 for(const mode of Object.keys(search.selected)){
  output[mode]=await check(mode,labels,source)
  console.error(mode,output[mode])
 }
 console.log(JSON.stringify(output,null,2))
}
main().catch(e=>{console.error(e);process.exitCode=1})
