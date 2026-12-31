// Extract the 15-by-9 receptive fields of the original normalized SIMD grids.
// Each row contains 8 labels and one row-major (15,9,16) float32 patch.
'use strict'
const assert=require('node:assert/strict')
const {Model,original,api}=require('../wide26/trace.cjs')
const {batch}=require('../wide26/batch.cjs')
const stride=8+15*9*16

function schedule(row){
 // For each GT take the nearest three scales on the log-height axis.
 const levels=[]
 for(let s=3; s<row.height/9.6; s*=1.18){
  const U=Math.ceil(row.width/s)+6,V=Math.ceil(row.height/s)+4
  if(U>=9&&V>=15)levels.push({s,ox:0,oy:0,size:[U,V],people:[]})
 }
 for(const g of row.gt){
  const distance=l=>Math.abs(Math.log(g.h/(12*l.s)))
  const nearest=levels.slice().sort((a,b)=>distance(a)-distance(b)).slice(0,3)
  for(const l of nearest)l.people.push(g)
 }
 // Include several scales with no assigned person to mine background.
 const extra=levels.filter(l=>!l.people.length)
 const chosen=new Set([extra[Math.floor(extra.length/4)],extra[Math.floor(3*extra.length/4)]])
 return levels.filter(l=>l.people.length||chosen.has(l))
}

function sample(row,level,tops,random){
 const {s,size:[U,V]}=level,W=U-8,H=V-14
 const selected=new Map(),truth=row.gt.concat(row.ignore)
 for(const g of level.people){
  const x=(g.x+.5*g.w)/s-1.5,y=(g.y+.5*g.h)/s-5.5
  const cx=Math.min(W-1,Math.max(0,Math.round(x)))
  const cy=Math.min(H-1,Math.max(0,Math.round(y)))
  const dh=Math.log(g.h/(12*s)),cells=[]
  for(let j=Math.max(0,cy-1);j<=Math.min(H-1,cy+1);j++){
   for(let i=Math.max(0,cx-1);i<=Math.min(W-1,cx+1);i++){
    const dx=x-i,dy=y-j
    const t=Math.exp(-.5*((dx/1.35)**2+(dy/1.8)**2+(dh/.29)**2))
    if(t<=.06||Math.abs(dx)>=g.w/(2*s)||Math.abs(dy)>=g.h/(2*s))continue
    const label=[t,dx,dy/1.5,2.25*Math.log(g.w/g.h/.37),4*dh,g.w/g.h,g.h,0]
    cells.push({k:j*W+i,order:i===cx&&j===cy?-1:random(),label})
   }
  }
  for(const {k,label} of cells.sort((a,b)=>a.order-b.order).slice(0,3)){
   if(!selected.has(k)||selected.get(k)[0]<label[0])selected.set(k,label)
  }
 }
 function background(k,b){
  if(selected.has(k))return false
  const x=(k%W+1.5)*s,y=(Math.floor(k/W)+5.5)*s
  const anchor={x:x-2.22*s,y:y-6*s,w:4.44*s,h:12*s}
  for(const g of truth){
   if(g.w<=0||g.h<=0)continue
   const dx=(g.x+.5*g.w-x)/s,dy=(g.y+.5*g.h-y)/s,dh=Math.log(g.h/(12*s))
   if((dx/1.35)**2+(dy/1.8)**2+(dh/.29)**2<6)return false
   if(x>=g.x&&x<=g.x+g.w&&y>=g.y&&y<=g.y+g.h)return false
   if(api.iou(anchor,g)>=.15||(b&&api.iou(b,g)>=.15))return false
  }
  return true
 }
 const hard=tops.flatMap((z,i)=>api.hypotheses(z,U,s,0,0,i?2.5:1.35))
 let count=0
 for(const b of hard.sort((a,b)=>b.score-a.score)){
  if(!background(b.k,b))continue
  selected.set(b.k,[0,0,0,0,0,0,0,1])
  if(++count===2)break
 }
 for(let attempt=0;attempt<15;attempt++){
  const k=Math.floor(random()*W*H)
  if(!background(k))continue
  selected.set(k,[0,0,0,0,0,0,0,0])
  break
 }
 return selected
}

function make(){
 const model=new Model(original),k=model.kernels
 assert(k,'WebAssembly SIMD required')
 const {code}=k
 return (row,p)=>{
  let seed=row.id
  const random=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32)
  const {width:w,height:h}=row,parts=[]
  k.end()
  const r={pixels:k.alloc(p.length),integral:k.alloc(4*(w+1)*(h+1)+16),w,h,summed:false}
  k.bytes(r.pixels,p.length).set(p)
  for(const level of schedule(row)){
   const {s,size:[U,V]}=level
   const [a,b]=k.scan(r,level,[...model.grids,null])
   const cells=sample(row,level,[a,b],random)
   if(!cells.size)continue
   const mark=k.top,ptr=k.alloc(4*code.scan_size(w,U,V))
   code.describe_level(r.pixels,r.integral,w,h,U,V,s,0,0,ptr,ptr+4*(16*U*V+16))
   const grid=k.floats(ptr,16*U*V)
   const patch=new Float32Array(stride*cells.size)
   let off=0
   for(const [index,label] of cells){
    const x=index%(U-8),y=Math.floor(index/(U-8))
    assert(x+9<=U&&y+15<=V)
    patch.set(label,off);off+=8
    for(let j=y;j<y+15;j++){
     const i=16*(j*U+x)
     patch.set(grid.subarray(i,i+9*16),off);off+=9*16
    }
   }
   assert.equal(off,patch.length)
   parts.push(Buffer.from(patch.buffer))
   k.top=mark
  }
  k.end()
  return Buffer.concat(parts)
 }
}
module.exports={make,schedule,sample,stride}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
