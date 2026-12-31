// 36 inputs, in three groups of twelve for int4 storage.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const DIM=36,keys=['balanced','wide','stable']
const clip=x=>Math.max(-5,Math.min(5,x))
function nearest(b,group){
 let best=0,match=null,confidence=0
 for(const a of group){
  const u=api.iou(a,b)
  if(u>best){best=u;match=a}
  confidence=Math.max(confidence,u/(1+Math.exp(-a.score)))
 }
 return {best,match,confidence}
}
function features(g,w,h,side){
 const {original,legacy,a}=g,base=original.filter(b=>b.score>=.7)
 const groups=[original,a,legacy,side],items=[]
 for(const [src,list] of groups.entries())for(const b of list){
  if(!(b.h>0&&b.w>0))continue
  const primary=src===0&&b.score>=.7
  const cx=b.x+.5*b.w,cy=b.y+.5*b.h,ar=Math.log(b.w/b.h)
  let overlap=0,near=0,aligned=0,count=0
  for(const q of base){
   if(b===q)continue
   const dx=(q.x+.5*q.w-cx)/b.h,dy=(q.y+.5*q.h-cy)/b.h
   const same=Math.exp(-5*Math.log(q.h/b.h)**2),row=same*Math.exp(-9*dy*dy)
   overlap=Math.max(overlap,api.iou(q,b))
   near=Math.max(near,row*Math.exp(-dx*dx))
   aligned+=row
   count+=same
  }
  if(!primary&&overlap>=.5)continue
  const x=[Math.log(b.h/75),ar,Math.abs(ar+.8),b.h/h,Math.abs(cx/w-.5),cy/h,
   Math.min(1,b.x/b.w,(w-b.x-b.w)/b.w),2*overlap,near,Math.log1p(aligned),Math.log1p(count),
   Math.log1p(base.length)]
  const support=groups.map(group=>nearest(b,group))
  for(const [i,{best:u,match:q,confidence}] of support.entries()){
   const z=clip(q?.score??0)
   x.push(+(src===i),u,u*z,confidence,
    i?u*clip(q?.patch??0):u*u,i?u*clip(q?.head??0):u*Math.max(0,z-.7))
  }
  assert.equal(x.length,DIM)
  items.push({b,src,primary,overlap,x:Float32Array.from(x),old:support[2],side:support[3]})
 }
 return {base,items,legacy}
}
function load(root,split,row,key,hash){
 const g=JSON.parse(fs.readFileSync(path.join(root,split,row.id+'.bin')))
 assert.equal(g.id,row.id)
 const i=keys.indexOf(key)
 assert.equal(g.hashes[i],hash)
 return features(g,row.width,row.height,g.side[i])
}
function write(manifest,root,key){
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,1366)
 const hash=digest(fs.readFileSync(path.join(root,key,'body.bin')))
 const files=[0,1].map(view=>fs.openSync(path.join(root,key+'-'+view+'.dat'),'wx'))
 const rect=b=>[b.x,b.y,b.w,b.h,b.score]
 try{
  for(const row of rows){
   const {base,items}=load(root,'cal',row,key,hash)
   for(const [view,fd] of files.entries()){
    // view 0 targets missed people, view 1 learns from primary boxes too.
    const list=view?items:items.filter(t=>!t.primary)
    const buf=new Float32Array(list.length*DIM)
    list.forEach(({x},i)=>buf.set(x,i*DIM))
    const boxes=list.map(({b,src})=>[...rect(b),src])
    fs.writeSync(fd,JSON.stringify({id:row.id,hash,view,base:view?[]:base.map(rect),boxes})+'\n')
    fs.writeSync(fd,buf)
   }
  }
 }finally{for(const fd of files)fs.closeSync(fd)}
}
module.exports={features,load,nearest,DIM,keys}
if(require.main===module)write(...process.argv.slice(2))
