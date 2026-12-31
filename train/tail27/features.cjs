// One descriptor for calibration, development and inference.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const DIM=52
const cut=x=>Math.max(-6,Math.min(6,x))
const sig=x=>1/(1+Math.exp(-x))
function features(b,base,original,legacy){
 const {stats:s,score:z,likelihood:lh,patch,q}=b
 const ar=Math.log(b.w/b.h),sm=Math.log(b.h/75)
 const x=[cut(z),sig(z),cut(q),cut(patch),cut(lh),sig(lh),ar,Math.abs(ar+.8),sm,+ (sm<0),
  ...[0,1,2,4,5,6,7,12,13,14,16,20,21,23,24,25,26,27,28,34].map(i=>cut(s[i]))]
 for(const list of [original,legacy]){
  let best=0,t=null
  for(const a of list){
   const u=api.iou(b,a)
   if(u>best){t=a;best=u}
  }
  x.push(best,best*cut(t?.score??0),best*sig(t?.score??0),
   best*cut(t?.peak??t?.score??0),best*(t?Math.log(t.w/b.w):0))
 }
 let overlap=0,close=0,aligned=0,similar=0,above=0,support=0
 for(const a of base){
  const u=api.iou(b,a)
  overlap=Math.max(overlap,u)
  const dx=(a.x+a.w*.5-b.x-b.w*.5)/b.h,dy=(a.y+a.h*.5-b.y-b.h*.5)/b.h
  const dh=Math.log(a.h/b.h)
  const size=Math.exp(-6*dh*dh),row=size*Math.exp(-10*dy*dy)
  close=Math.max(close,row*Math.exp(-.8*dx*dx))
  similar+=size
  aligned=Math.max(row,aligned)
  above+=size*Math.exp(-5*dx*dx)*(dy<0)
  support+=row*sig(a.score)
 }
 x.push(Math.log1p(base.length),overlap,overlap*overlap,close,aligned,Math.log1p(similar),
     Math.log1p(above),Math.log1p(support),cut(z)*ar,cut(lh)*sm,cut(q)*sm,sm*ar)
 assert.equal(x.length,DIM)
 return Float32Array.from(x)
}
function load(dir,row,hash){
 const data=JSON.parse(fs.readFileSync(path.join(dir,row.id+'.bin')))
 assert.equal(data.id,row.id)
 const i=data.hashes.indexOf(hash)
 assert(i>=0,'Grid cache for this head was not found')
 return {original:data.original,legacy:data.legacy,side:data.side[i]}
}
function calibration(file,dir,model,out){
 const hash=digest(fs.readFileSync(model)),rows=JSON.parse(fs.readFileSync(file))
 const fd=fs.openSync(out,'w')
 try{
  for(const row of rows){
   const {original,legacy,side}=load(dir,row,hash),base=original.filter(b=>b.score>=.7)
   const xywh=b=>[b.x,b.y,b.w,b.h]
   const meta={id:row.id,base:base.map(b=>[...xywh(b),b.score]),side:side.map(xywh),hash}
   fs.writeSync(fd,JSON.stringify(meta)+'\n')
   for(const b of side)fs.writeSync(fd,features(b,base,original,legacy))
  }
 }finally{fs.closeSync(fd)}
}
module.exports={features,DIM,load}
if(require.main===module)calibration(...process.argv.slice(2))
