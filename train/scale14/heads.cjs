'use strict'
// Visible COCO landmarks supervise a small head and shoulder classifier.
// Do not mine unannotated face regions or crowd boxes as negative patches.
const {api,scan,sharp,dir,read}=require('./io.cjs')
const {headPatch,iou}=api
const fs=require('node:fs')
let seed=820824
const rng=()=>(seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32
function points(b){
 const k=b.keypoints
 let x=0,y=0,n=0
 for(let i=0;i<15;i+=3)if(k[i+2]===2){x+=k[i];y+=k[i+1];n++}
 const z=.12*b.h+.16*b.w
 return n?{x:x/n,y:y/n,z}:null
}
async function train(){
 const rows=read(dir+'/pose13.json'),fd=fs.openSync('headtrain.f','w')
 const start=Date.now()
 let N=0,M=0
 for(let [i,r]of rows.entries()){
  const p=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer(),w=r.width,h=r.height
  const heads=r.gt.map(points).filter(Boolean)
  const output=[]
  const emit=(t,x,y,z)=>{
   output.push(t,...headPatch(p,w,h,x,y,z))
   if(t)N++;else M++
  }
  for(const {x,y,z} of heads){
   emit(1,x,y,z)
   for(let k=0;k<3;k++)emit(1,x+(rng()-.5)*.35*z,y+(rng()-.5)*.32*z,z*Math.exp((rng()-.5)*.42))
  }
  const cand=[]
  for(let b of scan(r,'orig')){
   if(cand.some(e=>iou(b,e)>.3)||r.gt.some(g=>iou(b,g)>.28)||r.ignore.some(g=>iou(b,g)>.25))continue
   cand.push(b)
   if(cand.length>=12)break
  }
  const maybe=r.gt.filter(b=>!points(b)).concat(r.ignore)
  function neg(x,y,z){
   if(x<0||x>=w||y<0||y>=h)return
   if(heads.some(a=>Math.hypot(a.x-x,a.y-y)<Math.max(a.z,z)*.65))return
   if(maybe.some(a=>a.x<=x&&a.x+a.w>=x&&a.y<=y&&a.y+a.h>=y))return
   emit(0,x,y,z)
  }
  for(const b of cand){
   const z=.12*b.h+.16*b.w
   neg(b.x+.5*b.w,b.y+.54*z,z)
  }
  for(const g of r.gt){
   const z=.12*g.h+.16*g.w
   neg(g.x+.5*g.w,g.y+(.38+.45*rng())*g.h,z)
   neg(g.x+.5*g.w+(rng()>.5?1:-1)*z,g.y+.54*z,z)
  }
  fs.writeSync(fd,Buffer.from(Float32Array.from(output).buffer))
  if(i%200===0)console.log(i,N,M,(Date.now()-start)/1e3)
 }
 fs.closeSync(fd)
 console.log('head training',N,M)
}
train().catch(e=>{console.error(e);process.exitCode=1})
