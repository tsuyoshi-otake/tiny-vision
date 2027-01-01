// Train one quantized classifier for verifying retained detections and
// recovering uncovered people. Use the original matching order for the labels.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const {read}=require('./cache.cjs')
const {api}=require('../wide26/trace.cjs')
const {score}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {features,DIM}=require('./features.cjs')

function examples(row,g,obs,id){
 const {base,keep,extra}=obs
 const seen=hits(row,base,score(row,base))
 const targets=new Set()
 const group=!row.gt.length?0:row.gt.some(b=>b.standing)?1:2
 const matched=gt=>[g.legacy,g.side[0]].every(list=>list.some(b=>api.iou(b,gt)>=.5))
 const shared=row.gt.map(matched)
 const records=[]
 const repeats=new Map()
 for(const {b,primary,values} of [...keep,...extra]){
  let index=-1,best=.5
  row.gt.forEach((gt,i)=>{
   if((primary?targets:seen).has(i))return
   const v=api.iou(gt,b)
   if(v>=best){index=i;best=v}
  })
  if(primary&&index>=0)targets.add(index)
  if(index<0&&row.ignore.some(gt=>api.iou(b,gt)>=.5))continue
  const good=index>=0
  if(good&&!primary)repeats.set(index,(repeats.get(index)||0)+1)
  records.push({index,primary,v:[id,group,+primary,+good,+(good&&!primary&&shared[index]),
   1,Math.log(b.h),Math.log(b.w/b.h),...values]})
 }
 assert.deepEqual(targets,seen)
 return records.map(({index,primary,v})=>{
  if(index>=0&&!primary)v[5]=1/Math.sqrt(repeats.get(index))
  assert.equal(v.length,8+DIM)
  return v
 })
}
function extract(file,root,t){
 const rows=JSON.parse(fs.readFileSync(file))
 assert.equal(rows.length,1366)
 assert.equal(rows.reduce((n,r)=>n+r.gt.length,0),4874)
 const files=[0,1].map(aux=>fs.openSync(path.join(t,'data-'+aux+'.bin'),'wx'))
 try{
  for(const [i,row] of rows.entries()){
   const {g,views,probe}=read(row,root,t,'cal')
   for(const [aux,fd] of files.entries()){
    const obs=features(g,views,row.width,row.height,probe,{aux,local:true})
    fs.writeSync(fd,Float32Array.from(examples(row,g,obs,i).flat()))
   }
  }
 }finally{for(const f of files)fs.closeSync(f)}
}
module.exports={examples}
if(require.main===module)extract(...process.argv.slice(2))
