'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const pack=require('../pack-rank.cjs')
const unpack=Function(fs.readFileSync('person/rice.js','utf8')+';return unpackRank')()
const old=fs.readFileSync(process.argv[2]||'release/vision-5k-v15.bin')
const tail=old.subarray(4383,4395)
const stream=a=>Buffer.concat([Buffer.from(a),tail])
function check(raw,tailBytes=12){
 const encoded=pack(raw,tailBytes),n=raw.length-tailBytes
 const framed=Buffer.concat([Buffer.of(5),encoded,Buffer.of(8)])
 const result=unpack(framed.subarray(1,-1),n,tailBytes)
 assert.equal(result.constructor,Uint8Array)
 assert.deepEqual(Buffer.from(result),raw)
 assert.deepEqual(encoded.subarray(-tailBytes),raw.subarray(-tailBytes))
 assert.deepEqual(pack(result,tailBytes),encoded)
 return encoded
}
const blocks=[old.subarray(4230,4395),old.subarray(4395,4560),old.subarray(4560,4932)]
assert.deepEqual(blocks.map(b=>check(b).length),[143,141,353])
for(const n of [1,7,153,177,201,256,360])check(stream(Array.from({length:n},(_,i)=>i)))
for(const [value,code]of [[0,[1]],[-1,[3]],[1,[5]],[-128,[128,31]],[127,[128,30]]])
 assert.deepEqual(check(stream([value])),stream(code))
for(const invalid of [[0,1],[8],[65],[1,0],[]])assert.throws(()=>unpack(stream(invalid),1))
for(const n of [0,1.5,-1,NaN,Infinity,Number.MAX_SAFE_INTEGER])assert.throws(()=>unpack(stream([1]),n))
for(const [i,v]of [[0,0],[4,-1],[8,Infinity],[8,NaN]]){
 const b=stream([1])
 b.writeFloatLE(v,i+1)
 assert.throws(()=>pack(b),/classifier scale/)
 assert.throws(()=>unpack(b,1),/classifier scale/)
}
assert.throws(()=>pack(tail))
assert.throws(()=>pack([]))
assert.throws(()=>unpack([],1))
console.log('Lossless Rice k=5 for v15: 143 + 141 + 353 = 637 bytes')

const detail=fs.readFileSync('person/detail.bin')
const compact=check(detail,16)
assert.equal(compact.length,550)
for(const bad of [4,8,13,20]){
 assert.throws(()=>pack(detail,bad),/parameter length/)
 assert.throws(()=>unpack(compact,611,bad),/parameter length/)
}
for(const [i,v]of [[0,0],[4,-1],[8,0],[12,NaN]]){
 const raw=Buffer.from(detail),encoded=Buffer.from(compact)
 for(const b of [raw,encoded])b.writeFloatLE(v,b.length-16+i)
 assert.throws(()=>pack(raw,16),/classifier scale/)
 assert.throws(()=>unpack(encoded,611,16),/classifier scale/)
}
console.log('Lossless Rice k=5 for the 611 detail coefficients with a 16-byte tail.')
