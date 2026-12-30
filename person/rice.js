// Each Rice stream holds signed 8-bit coefficients, followed by the
// original scale(s) and bias as float32 values. Bit order is LSB first.
function unpackRank(bytes,count,tailBytes=12){
 if(tailBytes!==8&&tailBytes!==12&&tailBytes!==16)throw Error('Invalid parameter length')
 if(!(bytes instanceof Uint8Array)||!Number.isSafeInteger(count)||count<1)
  throw Error('Invalid rank input')
 const n=bytes.length-tailBytes
 if(n<Math.ceil(6*count/8)||n>Math.ceil(13*count/8))throw Error('Invalid rank length')
 const tail=new DataView(bytes.buffer,bytes.byteOffset+n,tailBytes)
 for(let i=0;i<tailBytes;i+=4){
  const v=tail.getFloat32(i,true)
  if(!Number.isFinite(v)||(i<tailBytes-4&&v<=0))throw Error('Invalid classifier scale')
 }
 const dst=new Uint8Array(count+tailBytes)
 let bit=0
 function read(){
  if(bit>=8*n)throw Error('Truncated rank')
  const value=(bytes[Math.floor(bit/8)]>>>(bit%8))&1
  bit++
  return value
 }
 for(let i=0;i<count;i++){
  let q=0
  while(!read())if(++q>7)throw Error('Invalid rank quotient')
  let z=q<<5
  for(let k=0;k<5;k++)z|=read()<<k
  dst[i]=(z>>>1)^-(z&1)
 }
 if(Math.ceil(bit/8)!==n||(bit%8&&bytes[n-1]>>>(bit%8)))throw Error('Invalid rank padding')
 dst.set(bytes.subarray(n),count)
 return dst
}
