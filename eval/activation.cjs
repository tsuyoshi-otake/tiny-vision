// Compare the optimized activation to the v14 reference on deterministic inputs.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const read=p=>fs.readFileSync(p,'utf8')
function extract(s){
 const a=s.indexOf('// Half of each set of filters'),b=s.indexOf('// rANS.',a)
 assert.ok(a>=0&&b>a)
 return s.slice(a,b)
}
const root=process.env.REPO||'.'
const base=read(root+'/release/tiny-vision-5k-v14.js')
const network=read(process.argv[2]||'person/network.js')
const code=base.replace(extract(base),()=>network)
const weights=fs.readFileSync(root+'/release/vision-5k-v14.bin')
const build=(s,wasm)=>new (Function('module','WebAssembly',s+';return TinyVision')({},wasm))(weights)
const activate=Function(network+';return activate')()
let state=327
const next=()=>state=(Math.imul(1664525,state)+1013904223)>>>0
const byte=()=>next()>>>24
for(let i=0;i<20;i++){
 const x=new Float32Array(1<<16),bits=new Uint32Array(x.buffer)
 for(let j=0;j<x.length;j++){
  if(i&1)x[j]=next()/2**28-8
  else bits[j]=(next()&0x807fffff)|((next()%132)<<23)
 }
 const old=x.map(v=>v/(1+Math.exp(-v)))
 activate(x,0,x.length)
 assert.deepEqual(Buffer.from(x.buffer),Buffer.from(old.buffer))
}
for(const wasm of [WebAssembly,null]){
 const ref=build(base,wasm),candidate=build(code,wasm)
 assert.equal(!!ref.person.net.wasm,!!candidate.person.net.wasm)
 for(const [U,V] of [[9,15],[12,19],[15,22],[26,24],[31,20],[54,42]]){
  const g={m:Uint8Array.from({length:U*V*15},byte),U,V}
  for(const [x,y] of [[ref.person.net,candidate.person.net],[ref.second,candidate.second]]){
   const before=x.run(g),after=y.run(g)
   assert.deepEqual(Buffer.from(before.buffer),Buffer.from(after.buffer))
   assert.deepEqual(Buffer.from(before.fm.buffer),Buffer.from(after.fm.buffer))
  }
 }
}
console.log('Exact SiLU and grid parity (1,310,720 random inputs and two networks on SIMD and JS)')
