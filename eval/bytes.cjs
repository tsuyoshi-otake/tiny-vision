// Count physical bytes independently by following each rANS decoder.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const model=fs.readFileSync('release/vision-5k-v20.bin')
const {rows,total,totals}=require('../model-bytes.cjs').layout(model)
let pos=0,index=0
function field(size,kind='weights'){
 const row=rows[index++]
 assert.deepEqual([row.start,row.size,row.kind],[pos,size,kind],row.label)
 pos+=size
}
function grid(shared){
 const freq=[...model.subarray(pos,pos+7)]
 freq.push(256-freq.reduce((a,b)=>a+b,0))
 assert.ok(freq.every(n=>n>0))
 const lower=1<<23
 let state=model.readUInt32LE(pos+7)
 assert.ok(state>=lower&&state<lower*256)
 field(11,'header')
 // Deltas use the same coding as the base. Adding a base code modulo 8
 // changes the decoded coefficient but consumes no additional bytes.
 for(const count of [1080,1152,1152,1152,384].slice(shared)){
  let end=pos
  for(let n=0;n<count;n++){
   let r=state%256,k=0
   while(r>=freq[k])r-=freq[k++]
   state=Math.floor(state/256)*freq[k]+r
   while(state<lower)state=state*256+model.readUInt8(end++)
  }
  field(end-pos)
 }
 assert.equal(state,lower)
 field(32*(5-shared)) // Affine parameters.
 field(30) // Output layer.
}
grid(0)
field(240)
field(118)
field(1,'settings')
field(1,'reserved')
for(const size of [13,23,42])field(size,'settings')
field(68)
field(550)
field(25,'settings')
assert.equal(pos,2968)
grid(3)
assert.equal(pos,3280)
grid(2)
assert.equal(pos,4124)
field(143)
field(141)
field(353)
field(18,'settings')
field(7,'settings')
field(1)
field(4,'settings')
field(54)
field(2,'settings')
field(2,'settings')
field(116)
field(8)
field(4,'settings')
assert.equal(index,rows.length)
assert.deepEqual([pos,total,model.length],[4977,4977,4977])
assert.deepEqual(totals,{weights:4802,settings:141,header:33,reserved:1})
console.log('Verified all v20 field offsets and sizes including three rANS streams.')
const {html,md}=require('../model-bytes.cjs').describe(model)
for(const {start,size} of rows){
 const end=size===1?'':'〜'+(start+size-1)
 assert.ok(html.includes('<small>位置 '+start+end+'</small>'))
 assert.ok(md.includes('| '+start+end+' |'))
}
assert.ok(fs.readFileSync('release/tiny-vision-5k-v20.html','utf8').includes(html),'standalone byte table')
assert.ok(fs.readFileSync('README.md','utf8').includes(md),'refresh the README with node model-bytes.cjs')
