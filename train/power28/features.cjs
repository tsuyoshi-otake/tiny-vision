// Cross-check release boxes, original B peaks, and power-generated peaks.
// Candidate scoring has no access to annotation or cohort fields.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {load}=require('../tail27/features.cjs')
const clip=x=>Math.max(-5,Math.min(x,5))
const sig=x=>1/(1+Math.exp(-x))
function vector(b,source,streams,base,w,h){
 const size=Math.log(b.h/75),ratio=Math.log(b.w/b.h),rel=b.h/h
 const cx=b.x+b.w/2,cy=b.y+b.h/2
 const edge=Math.min(b.x,w-b.x-b.w)/b.w,vert=Math.min(b.y,h-b.y-b.h)/b.h
 const x=[size,ratio,Math.abs(ratio+.8),rel,Math.log(rel),Math.abs(cx/w-.5),cy/h-.5,
   Math.min(edge,1),Math.min(vert,1),+(edge<.05),+(vert<.05),
   Math.log1p(base.length),+(base.length===0),+(b.h<75)]
 for(const [i,list] of streams.entries()){
  let best=0,t=null,other=0
  for(const a of list){
   const u=api.iou(a,b)
   if(u>best){best=u;t=a}
   if(a!==b)other=Math.max(other,u)
  }
  const z=clip(t?.score??0)
  x.push(+(i===source),best,best*z,best*sig(z),best**2,other,
   t?best*Math.log(t.w/b.w):0,t?best*Math.log(t.h/b.h):0)
  if(i>0)x.push(best*clip(t?.q??0),best*clip(t?.patch??0),best*clip(t?.peak??0),best*clip(t?.mass??0))
  if(i===2)x.push(best*clip(t?.likelihood??0))
 }
 let close=0,aligned=0,same=0,above=0,overlap=0
 for(const a of base){
  if(b===a)continue
  overlap=Math.max(overlap,api.iou(b,a))
  const dx=(a.x+a.w/2-cx)/b.h,dy=(a.y+a.h/2-cy)/b.h
  const s=Math.exp(-6*Math.log(a.h/b.h)**2),row=s*Math.exp(-9*dy*dy)
  close=Math.max(close,row*Math.exp(-dx*dx))
  aligned+=row;same+=s;above+=s*Math.exp(-4*dx*dx)*(dy<0)
 }
 x.push(close,Math.log1p(aligned),Math.log1p(same),Math.log1p(above),overlap)
 assert.equal(x.length,52)
 return Float32Array.from(x)
}
function candidates(g,w,h){
 const streams=[g.original,g.legacy,g.side],base=g.original.filter(b=>b.score>=.7)
 const rows=[]
 for(const [source,list] of streams.entries())for(const b of list){
  if(b.w>0&&b.h>0)rows.push({b,source,x:vector(b,source,streams,base,w,h)})
 }
 return {base,rows}
}
function calibration(file,dir,model,out){
 const hash=digest(fs.readFileSync(model)),rows=JSON.parse(fs.readFileSync(file))
 assert.equal(rows.length,1366)
 const fd=fs.openSync(out,'wx')
 try{
  for(const row of rows){
   const {rows:items}=candidates(load(dir,row,hash),row.width,row.height)
   const boxes=items.map(({b,source})=>[b.x,b.y,b.w,b.h,b.score,source])
   const matrix=new Float32Array(items.length*52)
   items.forEach(({x},i)=>matrix.set(x,52*i))
   fs.writeSync(fd,JSON.stringify({id:row.id,hash,boxes})+'\n')
   fs.writeSync(fd,matrix)
  }
 }finally{fs.closeSync(fd)}
}
module.exports={candidates}
if(require.main===module)calibration(...process.argv.slice(2))
