// Development ablation. Keep the primary and legacy predictions identical
// across all scorers. Only the order and cutoff of direct additions change.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {select,rank,pack,unpack}=require('./detector.cjs')
const {summary}=require('./replay.cjs')
const {missed}=require('./ceiling.cjs')
const {load,features}=require('./features.cjs')
const {score}=require('../wide26/eval.cjs')
const [mode,manifest,cache,model,...files]=process.argv.slice(2)
const data=fs.readFileSync(model),c=unpack(data),rows=JSON.parse(fs.readFileSync(manifest))
assert(c.verify&&c.peers===c.minimum&&c.limit===c.overlap&&c.maximum===0)
function eligible(row){
 const grid=load(cache,row,c.hash)
 const ranked=rank(grid,c)
 const keep=select(ranked,{...c,verify:false,minimum:Infinity})
 const side=grid.side.filter(b=>ranked.base.length>=c.minimum&&
   !ranked.base.some(a=>api.iou(a,b)>=c.overlap/100)&&!keep.some(a=>api.iou(a,b)>=.36))
 return {grid:{...grid,side},keep}
}
if(mode==='samples'){
 assert.equal(rows.length,1366)
 for(const row of rows){
  const {grid,keep}=eligible(row)
  if(!grid.side.length)continue
  const free=missed(row,keep)
  const base=grid.original.filter(b=>b.score>=.7)
  const items=[]
  for(const b of grid.side){
   const hit=g=>api.iou(g,b)>=.5
   const y=free.some(hit)
   if(!y&&row.ignore.some(hit))continue
   items.push([+y,...features(b,base,grid.original,grid.legacy)])
  }
  if(items.length)console.log(JSON.stringify({id:row.id,items}))
 }
}else if(mode==='dev'){
 assert.equal(rows.length,617)
 const test=rows.map(row=>({row,...eligible(row)}))
 const control=summary(test.map(t=>score(t.row,t.keep)))
 const reports=[]
 for(const file of [null,...files]){
  const bytes=file?fs.readFileSync(file):data.subarray(4929,4989)
  const cfg={...unpack(pack(data.subarray(4809,4929),bytes,c)),verify:false}
  const images=test.map(({row,grid,keep})=>({row,r:rank(grid,cfg),base:score(row,keep),n:keep.length}))
  const results=[]
  for(let floor=1;floor<=100;floor++){
   const counts=images.map(({r,n,row,base})=>{
    const out=select(r,{...cfg,floor})
    return out.length===n?base:score(row,out)
   })
   results.push({floor,...summary(counts)})
  }
  const best=results.filter(t=>t.bgFP<=control.bgFP).sort((a,b)=>b.f1-a.f1)[0]||null
  const additions=results.filter(t=>t.tp>control.tp).sort((a,b)=>b.f1-a.f1)
  const sample=results.filter(t=>[1,5,10,20,30,50,75,100].includes(t.floor))
  reports.push({name:file?require('node:path').basename(file):'original',hash:digest(bytes),
    thresholds:results.length,best,bestOverall:results.slice().sort((a,b)=>b.f1-a.f1)[0],
    bestWithMoreTP:additions[0]||null,sample})
 }
 console.log(JSON.stringify({images:rows.length,control,reports},null,2))
}else throw Error('expected samples or dev')
