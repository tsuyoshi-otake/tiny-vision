'use strict'
const assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {bank}=require('./cache.cjs')
const DIM=36
const clip=x=>Math.max(-5,Math.min(5,x))
function match(b,group,offset){
 let box=null,u=0,confidence=0
 for(const other of group){
  const v=api.iou(b,other)
  if(v>u){u=v;box=other}
  confidence=Math.max(confidence,v/(1+Math.exp(-other.score-offset)))
 }
 return {u,box,confidence}
}
// Evidence from the release, old B, expanded B, A and the two optional views.
// The presence of a nearby box and its score are measured separately.
function describe(b,base,groups,w,h,local){
 const x=b.x+b.w*.5,y=b.y+b.h*.5,ar=Math.log(b.w/b.h)
 let n=0,row=0,near=0,similar=0,cover=0,above=0
 for(const a of base){
  if(a===b)continue
  n++
  const dx=(a.x+.5*a.w-x)/b.h,dy=(a.y+.5*a.h-y)/b.h
  const scale=Math.exp(-5*Math.log(a.h/b.h)**2),aligned=scale*Math.exp(-12*dy*dy)
  similar+=scale
  near=Math.max(near,aligned*Math.exp(-dx*dx))
  row+=aligned
  if(dy<0)above=Math.max(above,Math.exp(-10*dx*dx))
  cover=Math.max(cover,api.iou(a,b))
 }
 const edge=Math.min(1,b.x/b.w,(w-b.x-b.w)/b.w)
 const vert=Math.min(1,b.y/b.h,(h-b.y-b.h)/b.h)
 const f=[Math.log(b.h/75),ar,Math.abs(ar+.8),y/h,edge,vert,
  Math.log1p(n),Math.log1p(similar),Math.log1p(row),near,above,cover]
 const streams=groups.map((g,i)=>match(b,g,i>=1&&i<=3?2:0))
 for(const s of streams)f.push(s.u,s.confidence)
 const [,old,side,a]=streams
 const aligned=(s,k)=>s.u*clip(s.box?.[k]??0)
 f.push(...local,aligned(side,'patch'),aligned(side,'peak'),aligned(side,'head'),
   aligned(side,'q'),aligned(old,'score'),aligned(a,'score'))
 const values=Float32Array.from(f)
 assert(values.length===DIM&&values.every(Number.isFinite))
 return {b,values,shared:old.u>=.5&&side.u>=.5,backing:Math.max(old.u,side.u)}
}
function features(g,views,w,h,probe,{aux,local},control=false){
 const groups=bank(g,aux?views:[[],[]])
 if(control)groups[2]=groups[1]
 const base=g.original.filter(b=>b.score>=.7)
 const keep=[],extra=[]
 for(const [src,list] of groups.entries())for(const [j,b] of list.entries()){
  const primary=src===0&&b.score>=.7
  if(!primary&&base.some(a=>api.iou(a,b)>=.36))continue
  const measurements=local?probe(b,control&&src===2?1:src,j):[0,0,0,0,0,0]
  const item={...describe(b,base,groups,w,h,measurements),src,primary}
  ;(primary?keep:extra).push(item)
 }
 return {base,keep,extra}
}
module.exports={DIM,features,describe,match}
