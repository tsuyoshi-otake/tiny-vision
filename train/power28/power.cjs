// Reconstruct ten weights from one printable byte, exactly once per model.
'use strict'
const assert=require('node:assert/strict')
function powers(seed){
 assert(Number.isInteger(seed)&&seed>=32&&seed<=126,'Expected printable ASCII')
 const a=BigInt(seed),vec=new Float32Array(10)
 let z=BigInt.asIntN(64,a**10n)
 for(let j=0;j<10;j++){
  z=BigInt.asIntN(64,z*a)
  vec[j]=Number(z)*2**-63
 }
 return vec
}
function decode(bytes){
 const b=Buffer.from(bytes)
 assert.equal(b.length,123)
 const kernel=new Float32Array(48*20),bias=new Float32Array(10)
 const head=new Float32Array(90),offset=new Float32Array(5)
 for(let t=0;t<48;t++){
  const v=powers(b[t])
  for(let j=0;j<10;j++){
   const gain=Math.fround(2**((b[48+j]-128)/16))
   kernel[20*t+j]=kernel[20*(t^8)+10+j]=v[j]*gain
  }
 }
 for(let i=0;i<10;i++)bias[i]=b.readInt8(58+i)/64
 for(let j=0;j<5;j++){
  const scale=2**((b[113+j]-128)/16)
  for(let i=0;i<18;i++){
   const code=(b[68+j*9+(i>>1)]>>(4*(i&1)))&15
   head[j*18+i]=(code>=8?code-16:code)*scale
  }
  offset[j]=b.readInt8(118+j)/(j?48:16)
 }
 assert.equal(offset[1],0)
 return {kernel,bias,head,offset}
}
module.exports={powers,decode}
