// Verify the compressed fields byte-for-byte, including an unaligned input.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=p=>fs.readFileSync(p)
const TinyVision=require('../release/tiny-vision-5k-v18.js')
const bytes=read('release/vision-5k-v18.bin')
const src=Buffer.concat([Buffer.alloc(1),bytes])
const m=new TinyVision(new Uint8Array(src.buffer,src.byteOffset+1,bytes.length))
const old=require('./model.cjs')('v17')
assert.deepEqual(Buffer.from(m.coverage),old.coverage)
for(const key of ['config','rank','headWeights','fine'])
 assert.deepEqual(key==='config'?Buffer.from(m[key]):m[key],old[key])
for(let j=0;j<2;j++)for(const key of ['conv','head','bias'])
 assert.deepEqual(m.grids[j][key],old.grids[j][key])
assert.deepEqual(bytes.subarray(0,2393),read('release/vision-5k-v17.bin').subarray(0,2393))
const bad=Buffer.from(bytes)
bad.fill(255,2393,2927)
assert.throws(()=>new TinyVision(bad))
console.log('Verified the v17 detector, both reconstructed grids and all classifiers.')
// Compare every recorded prediction at the default threshold, including scores.
for(const [split,n] of [['val8',200],['check8',300],['bgtest8',150]]){
 const rows=v=>JSON.parse(read('results/'+v+'-'+split+'.json')).rows
 const current=rows('v18')
 assert.equal(current.length,n)
 assert.deepEqual(current,rows('v17'),split)
}
console.log('All predictions on 650 photos match v17.')
