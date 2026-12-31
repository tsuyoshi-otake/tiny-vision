'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const {crc32}=require('node:zlib')
const {original}=require('../wide26/trace.cjs')
const full=require('../full30/codec.cjs')
const {pack,unpack}=require('./codec.cjs')
const source=full.unpack(fs.readFileSync(path.join(__dirname,'../full30/vision-full.bin'))).body
const rank=Buffer.from(Array.from({length:32},(_,i)=>255-i))
const settings=Buffer.from([255,0,1,128])

function roundtrip(body,r=rank,c=settings){
 const file=pack(body,r,c)
 const decoded=unpack(file)
 assert.deepEqual(decoded,{body,rank:r,settings:c})
 assert.deepEqual(pack(decoded.body,decoded.rank,decoded.settings),file)
 return file
}
function sample(next){
 const bytes=(size,base,radix)=>Buffer.from(Array.from({length:size},()=>base+next(radix)))
 return Buffer.concat([bytes(160,32,95),bytes(10,0,129),bytes(5,32,95),bytes(5,0,129),bytes(2,0,256)])
}
test('R31A keeps the published weights and recovers the trained F30A body exactly',()=>{
 const file=roundtrip(source)
 assert.equal(file.length,5000)
 assert.deepEqual(file.subarray(0,4805),original)
 assert.equal(file.toString('latin1',4805,4809),'R31A')
 assert.deepEqual(file.subarray(4960,4992),rank)
 assert.deepEqual(file.subarray(4992,4996),settings)
 assert.equal(file.readUInt32LE(4996),crc32(file.subarray(0,4996)))
})
test('mixed-radix extremes, first illegal code, and signed bias limits',()=>{
 const low=sample(()=>0),high=sample(n=>n-1)
 assert.deepEqual(roundtrip(low).subarray(4809,4960),Buffer.alloc(151))
 const file=roundtrip(high)
 const limit=95n**165n*129n**15n*256n**2n
 assert.equal(BigInt('0x'+file.toString('hex',4809,4960)),limit-1n)
 file.write(limit.toString(16).padStart(302,'0'),4809,'hex')
 file.writeUInt32LE(crc32(file.subarray(0,4996)),4996)
 assert.throws(()=>unpack(file),/Non-canonical/)
 low.writeInt8(-128,180)
 low.writeInt8(127,181)
 assert.equal(roundtrip(low).readUInt16BE(4958),0x807f)
})
test('seeded round trips for all fields',()=>{
 let state=3101
 const next=n=>((state=(Math.imul(state,1664525)+1013904223)>>>0)%n)
 const bytes=len=>Buffer.from(Array.from({length:len},()=>next(256)))
 for(let i=0;i<128;i++)roundtrip(sample(next),bytes(32),bytes(4))
})
test('invalid field ranges, wrong lengths, checksum and recomputed prefix errors',()=>{
 for(const [i,value] of [[0,31],[159,127],[160,129],[169,255],[170,31],[174,127],[175,129],[179,255]]){
  const bad=Buffer.from(source)
  bad[i]=value
  assert.throws(()=>pack(bad,rank,settings),/Invalid F30A/)
 }
 for(const i of [0,1,2]){
  const args=[source,rank,settings]
  args[i]=args[i].subarray(1)
  assert.throws(()=>pack(...args))
 }
 const file=pack(source,rank,settings)
 assert.throws(()=>unpack(file.subarray(1)),/5000/)
 assert.throws(()=>unpack(Buffer.concat([file,settings])),/5000/)
 for(const i of [0,4805,4809,4960,4992,4999]){
  const bad=Buffer.from(file)
  bad[i]^=1
  assert.throws(()=>unpack(bad),/Checksum/)
  if(i<4809){
   bad.writeUInt32LE(crc32(bad.subarray(0,4996)),4996)
   assert.throws(()=>unpack(bad),/prefix|R31A/)
  }
 }
})
