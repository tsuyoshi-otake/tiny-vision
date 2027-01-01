// F33A retains the direct32 CNN encoding and 36 signed int4 weights.
// Both the new view selector and the gates are stored in the 40-bit tail.
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const cnn=require('../direct32/codec.cjs')
const {decode}=require('../direct32/detector.cjs')
const fields=[['view',2,1],['minimum',2,1],['overlap',4,5],['nms',4,4],
 ['floor',7,1],['peers',2,1],['margin',3,25],['limit',3,5],['protect',4,20],
 ['aspect',4,5],['agreement',4,5],['vote',1,1]]
function encode(c){
 let n=0,shift=0
 for(const [name,bits,step] of fields){
  const d=c[name]/step
  assert(Number.isInteger(d)&&d>=0&&d<2**bits,'Invalid '+name)
  n+=d*2**shift
  shift+=bits
 }
 assert(shift===40&&c.limit&&c.overlap&&c.overlap<=50&&c.floor&&c.floor<=100&&c.nms&&c.agreement)
 const b=Buffer.alloc(5)
 b.writeUIntLE(n,0,5)
 return b
}
function parse(b){
 let n=b.readUIntLE(0,5)
 const c={}
 for(const [name,bits,step] of fields){
  c[name]=n%2**bits*step
  n=Math.floor(n/2**bits)
 }
 assert.deepEqual(encode(c),b)
 return c
}
function tag(bytes,name){
 bytes.write(name,4805,'ascii')
 bytes.writeUInt32LE(crc32(bytes.subarray(0,4996)),4996)
 return bytes
}
function pack(body,rank,c){
 return tag(cnn.pack(body,rank,encode(c)),'F33A')
}
function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,5000)
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,4996)),'Checksum mismatch')
 assert.equal(b.toString('latin1',4805,4809),'F33A')
 const {body,rank,settings}=cnn.unpack(tag(b,'D32A'))
 return {body,rank,params:decode(rank),c:parse(settings)}
}
module.exports={encode,parse,pack,unpack,decode}
