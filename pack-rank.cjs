'use strict'
// Zigzag int8, then Rice k=5. Each quotient is a run of zeros and one
// stop bit. Store remainders least significant bit first and zero-pad.
module.exports=function packRank(bytes,tailBytes=12){
 if(tailBytes!==8&&tailBytes!==12&&tailBytes!==16)throw Error('Invalid parameter length')
 if(!(bytes instanceof Uint8Array)||bytes.length<=tailBytes)throw Error('Invalid rank bytes')
 const n=bytes.length-tailBytes,tail=new DataView(bytes.buffer,bytes.byteOffset+n,tailBytes)
 for(let i=0;i<tailBytes;i+=4){
  const v=tail.getFloat32(i,true)
  if(!Number.isFinite(v)||(i<tailBytes-4&&v<=0))throw Error('Invalid classifier scale')
 }
 const a=new Int8Array(bytes.buffer,bytes.byteOffset,n)
 const dst=Buffer.alloc(Math.ceil(13*n/8)+tailBytes)
 let bit=0
 function put(b){
  if(b)dst[Math.floor(bit/8)]|=1<<(bit%8)
  bit++
 }
 for(const x of a){
  const z=(x<<1)^(x>>7)
  bit+=z>>5
  put(1)
  for(let k=0;k<5;k++)put(z&(1<<k))
 }
 const length=Math.ceil(bit/8)
 dst.set(bytes.subarray(n),length)
 return dst.subarray(0,length+tailBytes)
}
