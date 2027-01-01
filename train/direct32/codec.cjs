// D32A. The first 159 bytes of the training body are base-95 digits.
// Only the ASCII seeds are compressed. The other fields are byte-exact.
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {original}=require('../wide26/trace.cjs')
const {powers}=require('../power28/power.cjs')
const magic=Buffer.from('D32A')
const reversed=[0,7,6,5,4,3,2,1,8,9,10,11,12,13,14]

function pack(body,rank,settings){
 assert.equal(body.length,187)
 assert.equal(rank.length,23)
 assert.equal(settings.length,5)
 let n=0n
 for(let i=0;i<159;i++){
  assert(Number.isInteger(body[i])&&body[i]>=32&&body[i]<=126,'Expected printable ASCII')
  n=n*95n+BigInt(body[i]-32)
 }
 const digits=Buffer.from(n.toString(16).padStart(262,'0'),'hex')
 const file=Buffer.concat([original,magic,digits,Buffer.from(body).subarray(159),
   Buffer.from(rank),Buffer.from(settings),Buffer.alloc(4)])
 assert.equal(file.length,5000)
 file.writeUInt32LE(crc32(file.subarray(0,4996)),4996)
 return file
}
function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,5000,'Expected exactly 5000 bytes')
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,4996)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original),'Unexpected release prefix')
 assert(b.subarray(4805,4809).equals(magic),'Expected D32A')
 let n=BigInt('0x'+b.toString('hex',4809,4940))
 const body=Buffer.alloc(187)
 for(let i=158;i>=0;i--){
  body[i]=32+Number(n%95n)
  n/=95n
 }
 assert.equal(n,0n,'Non-canonical D32A digits')
 b.copy(body,159,4940,4968)
 return {body,rank:b.subarray(4968,4991),settings:b.subarray(4991,4996)}
}
function nibble(b,start,i){
 const q=(b[start+(i>>1)]>>((i&1)*4))&15
 return q<8?q:q-16
}
const scale=byte=>Math.fround(2**((byte-128)/16))

function decode(body){
 const b=Buffer.from(body)
 assert.equal(b.length,187)
 const coeff=new Float32Array(1590)
 for(let i=0;i<159;i++)coeff.set(powers(b[i]),10*i)
 // The unique half is contiguous in [row, column, input, output] order.
 // Reflection swaps the old 8-channel halves and new 2-channel halves separately.
 const layers=[]
 let k=0,t=0
 for(let i=0;i<5;i++){
  const kw=i===4?1:3,c=i?20:15,num=i===4?8:4,half=num/2
  const weights=new Float32Array(3*kw*c*num),bias=new Float32Array(num)
  const factor=scale(b[159+i])
  for(let p=0;p<3*kw;p++)for(let j=0;j<c;j++){
   const q=p+kw-1-2*(p%kw)
   const r=i?(j<16?j^8:j^2):reversed[j]
   for(let u=0;u<half;u++){
    weights[(p*c+j)*num+u]=weights[(q*c+r)*num+u+half]=coeff[k++]*factor
   }
  }
  for(let u=0;u<half;u++)bias[u]=bias[u+half]=nibble(b,164,t++)/8
  layers.push({weights,bias})
 }
 assert.equal(k,coeff.length)
 assert.equal(t,12)
 const head=new Float32Array(40),bias=new Float32Array(5)
 for(let j=0;j<5;j++){
  const factor=scale(b[180+j])
  for(let u=0;u<4;u++){
   const v=nibble(b,170,4*j+u)*factor
   head[8*j+u]=v
   head[8*j+4+u]=j===1?-v:v
  }
 }
 bias[0]=b.readInt8(185)/32
 bias[3]=b.readInt8(186)/64
 return {layers,head,bias}
}
module.exports={pack,unpack,decode}
