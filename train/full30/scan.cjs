// Use the published SIMD descriptor and the full30 CNN on every grid.
// The compiled module contains arithmetic only. Each worker owns its buffers.
'use strict'
const assert=require('node:assert/strict')
const run=require('./native.node')
const RECORDS=60*18
function network(net,head){
 const values=new Float32Array((4*9+3)*256+5*16+85)
 let p=0
 for(const l of net.conv){
  for(let i=0;i<3*l.kw;i++){
   values.set(l.weights.subarray(i*l.c*16,(i+1)*l.c*16),p)
   p+=256 // 15 inputs in layer 1, last channel zero-padded
  }
  values.set(l.bias,p)
  p+=16
 }
 assert.equal(p,values.length-85)
 assert.equal(head.head.length,80)
 assert.equal(head.bias.length,5)
 values.set(head.head,p)
 values.set(head.bias,p+80)
 return values
}
function adapters(blocks){
 assert.equal(blocks.length,5)
 // Reorder the 20 hidden units so that the 16 mixed into the main path
 // occupy a contiguous vector. Pad the final four for aligned row strides.
 const out=new Float32Array(5*(16*32+20*16+2))
 let p=0
 for(const {U,V,r,gain} of blocks){
  assert.equal(U.length,16*20)
  assert.equal(V.length,20*16)
  for(let i=0;i<20;i++){
   const j=[0,1,2,3,4,5,6,7,10,11,12,13,14,15,16,17,8,9,18,19][i]
   for(let k=0;k<16;k++){
    out[p+32*k+i]=U[20*k+j]
    out[p+512+16*i+k]=V[16*j+k]
   }
  }
  p+=832
  out[p++]=r
  out[p++]=gain
 }
 assert(out.every(Number.isFinite))
 return out
}
function forward(net,blocks,head,input,W,H){
 const out=new Float32Array(16*(W-8)*(H-14)),empty=new Float32Array()
 run(input,W,H,adapters(blocks),network(net,head),empty,empty,new Float32Array(W*H*64),out,true)
 return out
}
function install(model,blocks,heads){
 assert(model.kernels,'WebAssembly SIMD needed for input grids')
 const all=[model.person.net,...model.grids]
 const packed=new Map(all.map((net,i)=>[net,network(net,heads[i])]))
 const layers=adapters(blocks),empty=new Float32Array()
 const get=net=>net?packed.get(net):empty
 // The release's plain-JS fallback has only 16 channels, so reject it
 // explicitly if a raster cannot be handled by the SIMD path.
 for(const net of all)net.pair=()=>{throw Error('full30 needs a SIMD raster')}
 model.kernels.scan=function(r,{s,ox,oy,size:[w,h]},nets){
  const mark=this.top,code=this.code
  try{
   if(!r.summed)code.integral(r.pixels,r.w,r.h,r.integral)
   r.summed=true
   const cells=w*h,work=this.alloc(4*code.scan_size(r.w,w,h))
   code.describe_level(r.pixels,r.integral,r.w,r.h,w,h,s,ox,oy,work,work+4*(16*cells+16))
   // The descriptor is consumed by the first convolution before this
   // buffer is reused. Keep all intermediate grids in the same WASM arena.
   const out=this.floats(this.records,3*RECORDS)
   run(this.floats(work,16*cells),w,h,layers,get(nets[0]),get(nets[1]),get(nets[2]),
       this.floats(work,64*cells),out,false)
   const n=Math.min(60,(w-8)*(h-14))*18
   return nets.map((net,i)=>net?out.slice(RECORDS*i,RECORDS*i+n):null)
  }finally{this.top=mark}
 }
 return model
}
module.exports={install,forward}
