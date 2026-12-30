// Check that the optional third classification shares the first three
// convolutions of A and that the voting weight cannot change a score.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const read=p=>fs.readFileSync(p)
const blob=read('release/vision-5k-v17.bin')
const src=read('release/tiny-vision-5k-v17.js').toString()
const {TinyVision,voteSize,fineScore}=Function('module',src+';return {TinyVision,voteSize,fineScore}')()
const previous=read('release/vision-5k-v16.bin')
const model=new TinyVision(blob)
assert.deepEqual(blob,Buffer.concat([previous,read('person/vote17.bin'),
 Buffer.from([2,4,44,65]),read('person/far17.bin')]))
assert.deepEqual([...model.config.slice(25)],[13,2,4,44,65])
for(const i of [4892,4893,4894,4943,4947]){
 const copy=Buffer.from(blob)
 if(i<4943)copy[i]=i===4892?65:0
 else copy.writeFloatLE(NaN,i)
 assert.throws(()=>new TinyVision(copy),/settings|classifier scale/)
}
for(const wasm of [WebAssembly,undefined]){
 const C=Function('module','WebAssembly',src+';return TinyVision')({},wasm)
 const m=new C(new Uint8Array(blob)),[a,b]=m.grids,fine=m.person.net
 for(let i=0;i<3;i++)assert.deepEqual(a.conv[i],fine.conv[i])
 for(const [U,V] of [[9,15],[19,28],[11,21]]){
  const g={U,V,m:Uint8Array.from({length:U*V*15},(_,i)=>(i*97+(i>>5))&255)}
  const output=a.pair(g,b,fine)
  assert.deepEqual(output,[a.run(g),b.run(g),fine.run(g)])
  assert.deepEqual(a.pair(g,b),output.slice(0,2))
 }
}
const b={x:50,y:50,w:40,h:80,score:1.25}
const large={b:{x:45,y:40,w:50,h:100}},distant={b:{...b,x:250}}
const adjust=peaks=>voteSize(b,peaks,320,240,.36,13)
assert.deepEqual(adjust([[],[distant]]),b)
const one=adjust([[large],[]]),two=adjust([[distant,large],[large]])
assert.equal(one.score,b.score)
assert.ok(one.w>b.w&&two.w>one.w)
assert.ok(Math.abs(two.w/b.w-1.25**(13/128))<1e-12)
assert.equal(two.x+two.w/2,b.x+b.w/2)
assert.equal(two.y+two.h/2,b.y+b.h/2)
assert.deepEqual(adjust([[large,{b}],[]]),b)
const x=Array(45).fill(0)
const score=head=>fineScore(x,model.fine,model.config,head)
assert.equal(score(-1),score(.8))
assert.equal(score(2.8),score(5))
assert.ok(score(2.8)>score(.8))
const before=score(.8)
x[17]=1
assert.ok(Math.abs(score(.8)-before-.65-model.fine.getFloat32(46,true)*model.fine.getInt8(17))<1e-12)
console.log('Verified shared fine grid, scale voting, and group scoring for v17.')
