'use strict'
// Check the shipped stream using only the current release and its build components.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const root=path.resolve(__dirname,'..'),read=file=>fs.readFileSync(path.join(root,file))
const model=read('release/vision-5k-v25.bin')
const code=read('release/tiny-vision-5k-v25.js').toString()
const pack=require('../pack25.cjs')
const rows=[]
let pos=0
const raw=Buffer.from(pack.expand25(model,(i,start,size)=>{
 assert.equal(i,rows.length)
 assert.equal(start,pos)
 assert.ok(size>0)
 rows.push(size)
 pos+=size
}))
assert.deepEqual([raw.length,rows.length,pos,model.length],[5334,49,4805,4805])
assert.deepEqual(pack(raw),model)
for(const [name,start,end] of [
 ['stage',0,1887],['score',2325,2393],['detail',2393,3020],['deltas18',3045,4201],
 ['rank',4201,4531],['head',4531,4903],['vote17',4928,4929],['far17',4933,4987],
 ['filter20',4991,5138],['peers22',5142,5244],['overlap24',5249,5334]
])assert.deepEqual(raw.subarray(start,end),read('person/'+name+'.bin'),name)
const expose=Function('module','WebAssembly',code+';return {TinyVision,expand25}')
const offset=new Uint8Array(model.length+7).subarray(7)
offset.set(model)
for(const wasm of [WebAssembly,undefined]){
 const {TinyVision,expand25}=expose(undefined,wasm)
 assert.deepEqual(Buffer.from(expand25(offset)),raw)
 const m=new TinyVision(offset)
 assert.deepEqual(Buffer.from(m.coverage),raw.subarray(2260,3045))
 assert.deepEqual(Buffer.concat(m.rank),raw.subarray(4201,4531))
 assert.deepEqual(Buffer.from(m.guard),raw.subarray(5134,5141))
 assert.deepEqual(Buffer.from(m.peerWeights),raw.subarray(5142,5244))
 assert.deepEqual(Buffer.from(m.pair),raw.subarray(5249))
 assert.throws(()=>new TinyVision(model.subarray(1)))
}
for(const i of [0,4,8,model.length-1]){
 const bad=Buffer.from(model)
 bad[i]^=1
 assert.throws(()=>pack.expand25(bad))
}
console.log('OK 49 compact fields, raw components, exact repack, unaligned input, JS and Wasm loaders')
