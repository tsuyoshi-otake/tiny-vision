// Collect the body detections and both pyramid streams in one image pass.
// Frozen controls use the same numerical path with the residuals turned off.
'use strict'
const fs=require('node:fs')
const {Model,original,api,digest}=require('../wide26/trace.cjs')
const {batch}=require('../wide26/batch.cjs')
const {decode}=require('./codec.cjs')
const {install}=require('./scan.cjs')
function createStreams(body,frozen=false){
 const model=new Model(original)
 const nets=[model.person.net,...model.grids]
 const {blocks,heads}=decode(body,nets)
 if(frozen)for(const layer of blocks)layer.r=layer.gain=0
 install(model,blocks,frozen?nets:heads)
 const k=model.kernels,scan=k.scan,c=model.config
 let buffers
 k.scan=function(r,l,selected){
  const out=scan.call(this,r,l,selected)
  if(buffers&&selected[1]===model.grids[1]){
   for(let j=0;j<2;j++)buffers[j].push(...api.hypotheses(out[j],l.size[0],l.s,l.ox,l.oy,c[j?15:17]/100))
  }
  return out
 }
 function run(p,w,h){
  buffers=[[],[]]
  try{
   const initial=model.run(p,w,h,{threshold:-10})
   const base=initial.filter(b=>b.score>=.7)
   const peaks=model.accelerate(p,w,h,()=>buffers.map((raw,j)=>{
    const rows=api.scalePeaks(model.person,p,w,h,raw,c[12],c[13],20)
    return rows.map(row=>{
     const {b}=row
     const x=api.peakVector(p,w,h,b,row,rows,base,true)
     const score=api.scaleScore(x,model.rank[j])
     return {x:b.x,y:b.y,w:b.w,h:b.h,score,patch:b.score,
             head:api.headLikelihood(p,w,h,b,model.headWeights)}
    }).sort((a,b)=>b.score-a.score)
   }))
   return {initial,peaks}
  }finally{buffers=null}
 }
 return {model,run}
}
function make(file,mode='expanded'){
 const body=fs.readFileSync(file)
 const engine=createStreams(body,mode==='frozen')
 const hash=digest(body)
 return (row,p)=>JSON.stringify({id:row.id,hash,mode,...engine.run(p,row.width,row.height)})
}
module.exports={createStreams}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
