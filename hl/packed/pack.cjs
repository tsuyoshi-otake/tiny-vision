'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')

// T27M -> T27H. Input validation is deliberately strict. Do not round,
// truncate or clip an old setting just to make a different model fit.
function pack(base,policy,samples){
 assert.equal(base.length,5000)
 assert.equal(base.toString('latin1',4805,4809),'T27M')
 assert.equal(crc32(base.subarray(0,4996)),base.readUInt32LE(4996))
 const result=Buffer.from(base)
 result.write('T27H',4805)
 result.fill(0,4839,4869)
 let bit=0
 function put(width,x){
  assert(Number.isInteger(x)&&x>=0&&x<2**width,'out-of-range field at bit '+bit)
  for(let i=0;i<width;i++,bit++)
   result[4839+(bit>>>3)]|=((x>>>i)&1)<<(bit&7)
 }
 const [ratio,limit,cap]=base.subarray(4839,4842)
 assert([37,74].includes(ratio)&&limit<=60)
 put(1,Number(ratio===74));put(6,limit-1);put(6,cap-1)
 const widths=[7,7,7,8,8,7,7]
 widths.forEach((width,i)=>put(width,base[4862+i]))
 for(let at=4842;at<4862;at+=5){
  const [sx,sy,border,height,flags]=base.subarray(at,at+5)
  assert(sx&&sy&&border<=50&&height<=64)
  put(8,sx);put(8,sy);put(6,border);put(6,height-24);put(8,flags)
 }
 assert.equal(bit,26*8)
 assert(['horizontal','vertical'].includes(policy.feature))
 assert(policy.cut<=1020)
 put(10,policy.cut)
 put(1,Number(policy.feature==='horizontal'))
 put(1,Number(policy.feature==='vertical'))
 put(4,Math.log2(samples))
 for(const order of [policy.left,policy.right]){
  assert.deepEqual([...order].sort(),[1,2,3,4])
  for(const id of order)put(2,id-1)
 }
 assert.equal(bit,30*8)
 result.writeUInt32LE(crc32(result.subarray(0,4996)),4996)
 return result
}
module.exports=pack
