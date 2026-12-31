'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const test=require('node:test')
const {original}=require('../wide26/trace.cjs')
const {pack,unpack,decode}=require('./codec.cjs')

const rank=Buffer.from(Array.from({length:23},(_,i)=>255-i))
const settings=Buffer.from([0,1,127,128,255])
function seal(file){
 file.writeUInt32LE(crc32(file.subarray(0,4996)),4996)
 return file
}
function check(body,r=rank,s=settings){
 const file=pack(body,r,s)
 assert.equal(file.length,5000)
 assert.deepEqual(file.subarray(0,4805),original)
 assert.equal(file.toString('ascii',4805,4809),'D32A')
 assert.deepEqual(file.subarray(4940,4968),body.subarray(159))
 assert.deepEqual(file.subarray(4968,4991),r)
 assert.deepEqual(file.subarray(4991,4996),s)
 assert.deepEqual(unpack(file),{body,rank:r,settings:s})
 return file
}

test('159 base-95 digits occupy 131 bytes in big-endian order',()=>{
 const digits=b=>BigInt('0x'+check(b).toString('hex',4809,4940))
 const b=Buffer.alloc(187,32)
 assert.equal(digits(b),0n)
 b[0]++
 b[158]+=2
 assert.equal(digits(b),95n**158n+2n)
 assert.equal(digits(b.fill(126)),95n**159n-1n)
 const next=check(b)
 Buffer.from((95n**159n).toString(16).padStart(262,'0'),'hex').copy(next,4809)
 assert.throws(()=>unpack(seal(next)),/Non-canonical/)
})
test('seeded input round trips preserve all raw bytes',()=>{
 let seed=3201
 const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>24)
 const bytes=n=>Buffer.from(Array.from({length:n},rand))
 for(let t=0;t<128;t++){
  const body=bytes(187)
  for(let i=0;i<159;i++)body[i]=32+body[i]%95
  check(body,bytes(23),bytes(5))
 }
})
test('invalid lengths, seed bounds, checksum, prefix and tag are rejected',()=>{
 const b=Buffer.alloc(187,64),file=check(b)
 assert.throws(()=>pack(b.subarray(1),rank,settings))
 assert.throws(()=>pack(b,rank.subarray(1),settings))
 assert.throws(()=>pack(b,rank,settings.subarray(1)))
 assert.throws(()=>decode(b.subarray(1)))
 assert.throws(()=>unpack(file.subarray(1)),/5000/)
 for(const i of [0,158])for(const x of [31,127]){
  const bad=Buffer.from(b)
  bad[i]=x
  assert.throws(()=>pack(bad,rank,settings),/ASCII/)
  assert.throws(()=>decode(bad),/ASCII/)
 }
 for(const i of [0,4805,4809,4940,4968,4991,4999]){
  const bad=Buffer.from(file)
  bad[i]^=1
  assert.throws(()=>unpack(bad),/Checksum/)
  if(i<4809)assert.throws(()=>unpack(seal(bad)),/prefix|D32A/)
 }
})
test('every direct spatial coefficient matches signed powers and its reflected partner',()=>{
 const b=Buffer.alloc(187)
 for(let i=0;i<159;i++)b[i]=32+i%95
 b.set([0,102,128,131,255],159)
 b.set([0x78,0x0f,0x36,0x8a,0x2c,0xe4],164)
 const {layers}=decode(b)
 assert.equal(layers.length,5)
 const biases=[-8,7,-1,0,6,3,-6,-8,-4,2,4,-2]
 const mod=1n<<64n,sign=1n<<63n
 let k=0,t=0
 for(const [i,{weights,bias}] of layers.entries()){
  const width=i===4?1:3,inputs=i?20:15,half=i===4?4:2
  const gain=Math.fround(Math.pow(2,(b[159+i]-128)/16))
  assert.equal(weights.length,3*width*inputs*half*2)
  assert.equal(bias.length,half*2)
  for(let j=0;j<half;j++){
   assert.equal(bias[j],biases[t++]/8)
   assert.equal(bias[j+half],bias[j])
  }
  const perm=i?[8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,18,19,16,17]:
               [0,7,6,5,4,3,2,1,8,9,10,11,12,13,14]
  const at=(y,x,c,j)=>weights[((y*width+x)*inputs+c)*2*half+j]
  for(let y=0;y<3;y++)for(let x=0;x<width;x++)for(let c=0;c<inputs;c++)for(let j=0;j<half;j++){
   const n=BigInt(b[Math.floor(k/10)])**BigInt(11+k%10)
   const signed=(n+sign)%mod-sign
   const expected=Math.fround(Math.fround(Number(signed)/Number(sign))*gain)
   assert.equal(at(y,x,c,j),expected)
   assert.equal(at(y,width-x-1,perm[c],j+half),expected)
   k++
  }
 }
 assert.equal(k,1590)
 assert.equal(t,12)
})
test('head reads signed nibbles low first and reflects horizontal displacement only',()=>{
 const b=Buffer.alloc(187,64)
 b.fill(0x78,170,180)
 b.set([112,128,144,160,176,128,127],180)
 const {layers,head,bias}=decode(b)
 for(const layer of layers)assert(layer.weights.every(x=>x===0))
 assert.deepEqual(Array.from(bias),[-4,0,0,127/64,0])
 for(let j=0;j<5;j++)for(let k=0;k<8;k++){
  const expected=(k%2?7:-8)*2**(j-1)*(k>=4&&j===1?-1:1)
  assert.equal(head[8*j+k],expected)
 }
})
