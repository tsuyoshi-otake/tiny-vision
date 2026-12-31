// Run the release as-is. Collect new B outputs over the same pyramid.
'use strict'
const fs=require('node:fs')
const {Model,original,api,digest}=require('../wide26/trace.cjs')
const {batch}=require('../wide26/batch.cjs')
const {decode}=require('./codec.cjs')
const {createScan}=require('./scan.cjs')
function createGrid(bodies){
 const model=new Model(original),k=model.kernels,c=model.config
 if(!k)throw Error('WebAssembly SIMD required')
 const scan=k.scan
 model.grids[0].pair=()=>{throw Error('Direct grid requires the SIMD photo path')}
 const extra=createScan(model.grids[1],bodies.map(decode))
 let buffers
 k.scan=function(r,l,nets){
  const out=scan.call(this,r,l,nets)
  if(buffers&&nets[1]===model.grids[1]){
   const {size:[u,v],s,ox,oy}=l,mark=this.top
   try{
    const w=this.alloc(4*this.code.scan_size(r.w,u,v))
    this.code.describe_level(r.pixels,r.integral,r.w,r.h,u,v,s,ox,oy,w,w+4*(16*u*v+16))
    const tops=extra(this.floats(w,16*u*v),u,v)
    for(const [i,z] of [out[0],out[1],...tops].entries())
     buffers[i].push(...api.hypotheses(z,u,s,ox,oy,c[i?15:17]/100))
   }finally{this.top=mark}
  }
  return out
 }
 function run(p,w,h){
  buffers=Array.from({length:2+bodies.length},()=>[])
  try{
   const initial=model.run(p,w,h,{threshold:-10}),base=initial.filter(b=>b.score>=.7)
   const arrays=model.accelerate(p,w,h,()=>buffers.map((raw,i)=>{
    const peaks=api.scalePeaks(model.person,p,w,h,raw,c[12],c[13],20)
    return peaks.map(q=>{
     const {b}=q,x=api.peakVector(p,w,h,b,q,peaks,base,true)
     const score=api.scaleScore(x,model.rank[i?1:0])
     return {x:b.x,y:b.y,w:b.w,h:b.h,score,patch:b.score,peak:q.x[0],strength:q.x[1],
      mass:q.x[20],votes:q.x[21],q:q.q,head:api.headLikelihood(p,w,h,b,model.headWeights)}
    }).sort((a,b)=>b.score-a.score)
   }))
   return {original:initial,a:arrays[0],legacy:arrays[1],side:arrays.slice(2)}
  }finally{buffers=null}
 }
 return {run}
}
function make(...files){
 const bodies=files.map(f=>fs.readFileSync(f)),hashes=bodies.map(digest),e=createGrid(bodies)
 return (row,p)=>JSON.stringify({id:row.id,hashes,...e.run(p,row.width,row.height)})
}
module.exports={createGrid}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
