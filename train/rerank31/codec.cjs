// R31A retains the complete v25.3 prefix. The F30A body uses only
// 95^165 * 129^15 * 256^2 distinct states (1206 bits, or 151 bytes).
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {original}=require('../wide26/trace.cjs')
const magic=Buffer.from('R31A')

// In F30A byte order, the first digit is the most significant.
// Preserve both signed bias bytes verbatim, including 0x80.
const digits=Array.from({length:182},(_,i)=>{
 if(i<160||(i>=170&&i<175))return [32,95n]
 return i<180?[0,129n]:[0,256n]
})

function pack(body,rank,settings){
 assert.equal(body.length,182)
 assert.equal(rank.length,32)
 assert.equal(settings.length,4)
 let n=0n
 for(const [i,[lo,radix]] of digits.entries()){
  const b=body[i]
  assert(Number.isInteger(b)&&b>=lo&&b<lo+Number(radix),'Invalid F30A byte at '+i)
  n=n*radix+BigInt(b-lo)
 }
 const compressed=Buffer.from(n.toString(16).padStart(302,'0'),'hex')
 const file=Buffer.concat([original,magic,compressed,Buffer.from(rank),Buffer.from(settings),Buffer.alloc(4)])
 assert.equal(file.length,5000)
 file.writeUInt32LE(crc32(file.subarray(0,4996)),4996)
 return file
}

function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,5000,'Expected exactly 5000 bytes')
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,4996)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original),'Unexpected release prefix')
 assert(b.subarray(4805,4809).equals(magic),'Expected R31A')
 let n=BigInt('0x'+b.toString('hex',4809,4960))
 const body=Buffer.alloc(182)
 for(let i=181;i>=0;i--){
  const [lo,radix]=digits[i]
  body[i]=lo+Number(n%radix)
  n/=radix
 }
 assert.equal(n,0n,'Non-canonical F30A body')
 return {body,rank:b.subarray(4960,4992),settings:b.subarray(4992,4996)}
}
module.exports={pack,unpack}
