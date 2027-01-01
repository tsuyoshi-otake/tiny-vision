// Collect B4 before the final 3x1 vertically dilated convolution. Rust's scan
// finishes with network B in workspaces a and b (person/kernels/lib.rs).
'use strict'
const assert=require('node:assert/strict')
const {instrument}=require('../wide26/trace.cjs')
function tap(){
 const engine=instrument()
 const kernels=engine.model.kernels
 if(!kernels)throw Error('tail27 requires CPU WebAssembly SIMD')
 const scan=kernels.scan
 let saved
 kernels.scan=function(r,level,nets){
  const mark=Math.ceil(this.top/64)*64
  if(nets[1]===engine.model.grids[1])saved=mark
  return scan.call(this,r,level,nets)
 }
 return {model:engine.model,run(p,w,h,fn){
  const result=engine.run(p,w,h,{threshold:-10},(b,W,H,s,top)=>{
   if(saved===undefined)throw Error('CPU SIMD scan unavailable')
   const a=kernels.floats(saved,W*(H+4)*16)
   saved=undefined
   const l=engine.model.grids[1].conv[4]
   const k=top[5]
   let x=l.bias[0]
   for(let t=0;t<48;t++)x+=l.weights[t*16]*a[16*k+(t>>4)*32*W+(t&15)]
   assert(Math.abs(x/(1+Math.exp(-x))-b[16*k])<.001,'Unexpected B4 layout')
   fn(a,b,W,H,s,top)
  })
  return result
 }}
}
module.exports={tap}
