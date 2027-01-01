// The release weights form the starting point for the shared B5 and
// original prediction head. Only updates to those two are stored.
'use strict'
const assert=require('node:assert/strict')
const {powers}=require('../power28/power.cjs')
const {readHead}=require('../wide26/proposals.cjs')
function decode(body){
 const b=Buffer.from(body)
 assert.equal(b.length,124,'Expected 124 bytes for the shared layer and heads')
 const kernel=new Float32Array(48*8),bias=new Float32Array(8)
 for(let i=0;i<48;i++){
  const v=powers(b[i])
  for(let j=0;j<8;j++)kernel[8*i+j]=v[j]*Math.fround(2**((b[48+j]-128)/16))
 }
 for(let j=0;j<8;j++)bias[j]=b.readInt8(56+j)/512
 const main=readHead(b.subarray(64,94)),side=readHead(b.subarray(94,124))
 // Residuals require finer resolution than absolute coefficients.
 for(let i=0;i<40;i++)main.head[i]/=8
 for(let j=0;j<5;j++)main.bias[j]/=8
 assert(main.bias[1]===0&&side.bias[1]===0)
 return {kernel,bias,main,side}
}
function initial(){
 const {Model,original}=require('../wide26/trace.cjs')
 const net=new Model(original).grids[1],l=net.conv[4]
 const w=Array.from({length:48},(_,t)=>Array.from(l.weights.slice(t*16,t*16+8)))
 const v=Array.from({length:8},(_,j)=>Array.from({length:5},(_,k)=>net.head[k*16+j]))
 return [w,Array.from(l.bias.slice(0,8)),v,Array.from(net.bias)]
}
module.exports={decode,initial}
if(require.main===module)console.log(JSON.stringify(initial()))
