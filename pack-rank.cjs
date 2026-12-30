'use strict'
// Zigzag int8, then Rice k=5. Each quotient is a run of zeros and one
// stop bit. Store remainders least significant bit first and zero-pad.
module.exports=function packRank(bytes){
 if(!(bytes instanceof Uint8Array)||bytes.length<=12)throw Error('Invalid rank bytes')
 const n=bytes.length-12,tail=new DataView(bytes.buffer,bytes.byteOffset+n,12)
 for(let i=0;i<12;i+=4){
  const v=tail.getFloat32(i,true)
  if(!Number.isFinite(v)||(i<8&&v<=0))throw Error('Invalid classifier scale')
 }
 const a=new Int8Array(bytes.buffer,bytes.byteOffset,n)
 const dst=Buffer.alloc(Math.ceil(13*n/8)+12)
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
 return dst.subarray(0,length+12)
}
