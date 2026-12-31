// The ranker sees predictions and their geometry only. No image IDs or annotations.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest,instrument}=require('../wide26/trace.cjs')
const {proposals}=require('../wide26/proposals.cjs')
const {more,defaults}=require('../wide26/views.cjs')
const {batch}=require('../wide26/batch.cjs')
const DIM=54
// A fixed minimum-height pass and/or a mirrored isotropic enlargement.
// The two bits for the passes are included in the four configuration bytes.
function table(view){
 assert(Number.isInteger(view)&&view>=0&&view<4)
 return [...(view&1?[100,100,0,32,0]:[]),...(view&2?[150,150,0,64,1]:[])]
}
function reference(){
 const engine=instrument()
 return (p,w,h,view,minimum=0)=>{
  const {original,legacy}=proposals(engine,p,w,h,[],{cap:20})
  const base=original.filter(b=>b.score>=.7)
  const views=base.length>=minimum?more(engine.model,p,w,h,table(view)):[]
  return {original,legacy,base,views}
 }
}
function make(){
 const run=reference()
 return (row,p)=>JSON.stringify({id:row.id,...run(p,row.width,row.height,3)})
}
function read(dir,id){
 const r=JSON.parse(fs.readFileSync(path.join(dir,id+'.bin')))
 assert.equal(r.id,id)
 return r
}
function cached(root,split,row,view){
 const folder=path.join(root,split+'-reference')
 const r=read(folder,row.id)
 const {original,legacy}=r,base=original.filter(b=>b.score>=.7)
 // The earlier wide26 caches contain the same two passes plus two unused ones.
 let pair=r.views
 if(!pair){
  const old=read(path.join(root,split+'-views'),row.id)
  assert.deepEqual(old.table,defaults)
  pair=[old.views[0],old.views[3]]
 }
 return {original,legacy,base,views:pair.filter((_,i)=>view&(1<<i))}
}
const clip=x=>Math.max(-5,Math.min(5,x))
function features({base,original,legacy,views},expanded,w,h){
 const groups=[expanded.initial,...expanded.peaks,original,legacy,views.flat()]
 const items=[]
 for(const [src,list] of groups.entries())for(const b of list){
  if(!(b.h>0&&b.w>0))continue
  let overlap=0,near=0,row=0,same=0,above=0,aligned=0
  const cx=b.x+.5*b.w,cy=b.y+.5*b.h
  for(const a of base){
   overlap=Math.max(overlap,api.iou(a,b))
   const dx=(a.x+.5*a.w-cx)/b.h,dy=(a.y+.5*a.h-cy)/b.h
   const s=Math.exp(-5*Math.log(a.h/b.h)**2)
   const horizontal=s*Math.exp(-9*dy*dy)
   near=Math.max(near,horizontal*Math.exp(-dx*dx))
   row+=horizontal
   aligned=Math.max(aligned,horizontal)
   same+=s
   if(dy<0)above+=s*Math.exp(-4*dx*dx)
  }
  if(overlap>=.5)continue
  const ar=Math.log(b.w/b.h),edge=Math.min(b.x,w-b.x-b.w)/b.w
  const x=[Math.log(b.h/75),ar,Math.abs(ar+.8),b.h/h,Math.abs(cx/w-.5),cy/h,
   Math.min(1,edge),Math.min(1,b.y/b.h),Math.min(1,(h-b.y-b.h)/b.h),
   2*overlap,near,Math.log1p(row),Math.log1p(same),Math.log1p(above),aligned,
   Math.log1p(base.length),+(base.length===0),+(b.h<75)]
  for(const [i,group] of groups.entries()){
   let m=0,a=null
   for(const q of group){
    const u=api.iou(b,q)
    if(u>m){m=u;a=q}
   }
   const z=clip(a?.score??0)
   x.push(+(src===i),m,m*z,m/(1+Math.exp(-z)),m*m)
   if(i===1||i===2||i===4){
    x.push(m*clip(a?.patch??0),m*clip((i===4?a?.peak:a?.head)??0))
   }
  }
  assert.equal(x.length,DIM)
  items.push({b,src,overlap,x:Float32Array.from(x)})
 }
 return {base,items,legacy}
}
function load(row,root,key,split,hash,view){
 const r=cached(root,split,row,view),e=read(path.join(root,split+'-'+key),row.id)
 assert(e.hash===hash&&e.mode==='expanded')
 return {r,e}
}
function write(manifest,root,key,view,file){
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,1366)
 const hash=digest(fs.readFileSync(path.join(root,key+'.bin')))
 const fd=fs.openSync(file,'wx')
 try{
  for(const row of rows){
   const {r,e}=load(row,root,key,'cal',hash,view)
   const {base,items}=features(r,e,row.width,row.height)
   const rect=b=>[b.x,b.y,b.w,b.h,b.score]
   const buf=new Float32Array(items.length*DIM)
   items.forEach(({x},i)=>buf.set(x,i*DIM))
   fs.writeSync(fd,JSON.stringify({id:row.id,hash,view,base:base.map(rect),boxes:items.map(({b,src})=>[...rect(b),src])})+'\n')
   fs.writeSync(fd,buf)
  }
 }finally{fs.closeSync(fd)}
}
module.exports={features,reference,load,table,DIM}
if(require.main===module){
 if(process.argv[2]==='--features'){
  const [manifest,root,key,view,file]=process.argv.slice(3)
  write(manifest,root,key,+view,file)
 }else batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
}
