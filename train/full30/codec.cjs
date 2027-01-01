// F30A. The release prefix supplies the spatial bases and verifier.
// Two banks per level generate 20 expanded channels and project back to 16.
'use strict'
const {crc32}=require('node:zlib')
const assert=require('node:assert/strict')
const {original,Model,digest}=require('../wide26/trace.cjs')
const {powers}=require('../power28/power.cjs')
function matrix(seeds){
 const a=new Float32Array(16*20)
 for(let i=0;i<16;i++){
  const v=powers(seeds[i])
  for(let j=0;j<10;j++)a[i*20+j]=a[(i^8)*20+10+j]=v[j]*.375
 }
 return a
}
const scale=b=>2**((b-160)/16)
function decode(buf,nets){
 const b=Buffer.from(buf)
 assert.equal(b.length,182)
 const blocks=Array.from({length:5},(_,i)=>{
  const U=matrix(b.subarray(32*i)),v=matrix(b.subarray(32*i+16))
  const V=Float32Array.from({length:320},(_,j)=>v[j%16*20+(j>>4)])
  return {U,V,r:scale(b[160+i*2]),gain:scale(b[161+i*2])}
 })
 const heads=nets.map(net=>{
  const head=net.head.slice(),bias=net.bias.slice()
  for(let j=0;j<5;j++){
   const p=powers(b[170+j])
   for(let i=0;i<16;i++){
    const q=p[i&7]*scale(b[175+j])
    head[j*16+i]+=j===1&&i>=8?-q:q
   }
  }
  bias[0]+=b.readInt8(180)/128
  bias[3]+=b.readInt8(181)/512
  return {head,bias}
 })
 return {blocks,heads}
}
function base(){
 const m=new Model(original)
 return [m.person.net,...m.grids]
}
function dump(){
 return base().map(net=>({layers:net.conv.map(l=>[Array.from(l.weights),Array.from(l.bias)]),
   head:Array.from(net.head),bias:Array.from(net.bias)}))
}
function pack(body,settings){
 assert.equal(body.length,182)
 assert.equal(settings.length,5)
 const bytes=Buffer.concat([original,Buffer.from('F30A'),body,Buffer.from(settings),Buffer.alloc(4)])
 bytes.writeUInt32LE(crc32(bytes.subarray(0,-4)),4996)
 unpack(bytes)
 return bytes
}
function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,5000,'Expected exactly 5000 bytes')
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,4996)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original)&&b.toString('latin1',4805,4809)==='F30A')
 const body=b.subarray(4809,4991),settings=b.subarray(4991,4996)
 for(const x of [...body.subarray(0,160),...body.subarray(170,175)])assert(x>=32&&x<=126,'Non-ASCII seed')
 for(const x of [...body.subarray(160,170),...body.subarray(175,180)])assert(x<=128,'Invalid residual gain')
 return {body,settings,hash:digest(body)}
}
module.exports={pack,unpack,decode,base,dump}
if(require.main===module)console.log(JSON.stringify(dump()))
