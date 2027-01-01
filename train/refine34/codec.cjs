// R34A uses the direct-convolution body plus a single 36-feature int4 head.
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const cnn=require('../direct32/codec.cjs')
const {decode}=require('../direct32/detector.cjs')
function encode(c){
 const {aux,local,scope,minimum,veto,protect,floor,nms,hybrid}=c
 assert([0,1].includes(hybrid))
 assert([aux,local,scope,minimum,veto,protect,floor,nms].every(Number.isInteger))
 assert([0,1].includes(aux)&&[0,1].includes(local)&&scope>=0&&scope<=2&&minimum>=0&&minimum<=3)
 assert(veto>=0&&veto<=100&&protect>=0&&protect<=255&&floor>0&&floor<=100&&nms>0&&nms<=36)
 return Buffer.from([aux+local*2+scope*4+minimum*16+hybrid*64,veto,protect,floor,nms])
}
function parse(b){
 const [bits,veto,protect,floor,nms]=b
 const c={aux:bits&1,local:(bits>>1)&1,scope:(bits>>2)&3,minimum:(bits>>4)&3,hybrid:bits>>6,veto,protect,floor,nms}
 assert.deepEqual(encode(c),b)
 return c
}
function tag(bytes,name){
 bytes.write(name,4805,'ascii')
 bytes.writeUInt32LE(crc32(bytes.subarray(0,4996)),4996)
 return bytes
}
function pack(body,rank,c){
 return tag(cnn.pack(body,rank,encode(c)),'R34A')
}
function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,5000)
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,4996)),'Bad checksum')
 assert.equal(b.toString('latin1',4805,4809),'R34A')
 const {body,rank,settings}=cnn.unpack(tag(b,'D32A'))
 return {body,rank,params:decode(rank),c:parse(settings)}
}
module.exports={encode,parse,pack,unpack,decode}
