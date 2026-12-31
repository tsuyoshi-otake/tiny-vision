// Compare every published range against bytes actually consumed by the adaptive decoder.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const model=fs.readFileSync('release/vision-5k-v24.bin')
const {rows,total,totals}=require('../model-bytes.cjs').layout(model)
const pack=require('../pack21.cjs')
let pos=0,index=0
const original=fs.readFileSync('release/vision-5k-v20.bin')
const previous=model.subarray(0,-85)
assert.deepEqual(previous,fs.readFileSync('release/vision-5k-v23.bin'))
const core=previous.subarray(0,-111)
assert.deepEqual(previous.subarray(0,-108),fs.readFileSync('release/vision-5k-v21.bin'))
const fixed=pack.expand21(core,(i,start,count)=>{
 assert.equal(start,pos)
 // Both old delta headers are reconstructed. Their rows take no file space.
 if(i===18||i===23){
  assert.equal(count,0)
  return
 }
 const row=rows[index++]
 const kind=i===0?'header':i===11?'reserved':
  [10,12,13,14,17,32,33,35,37,38,41].includes(i)?'settings':'weights'
 // The three appended limits belong to the last guard row.
 const size=i===41?count+3:count
 assert.deepEqual([row.start,row.size,row.kind],[pos,size,kind],row.label)
 pos+=size
})
assert.deepEqual(Buffer.from(fixed.subarray(0,4973)),original.subarray(0,4973))
assert.deepEqual(pack(fixed),core)
assert.deepEqual([...model.subarray(4717,4725)],[60,20,2,170,75,100,30,40])
assert.deepEqual(previous.subarray(0,-5),fs.readFileSync('release/vision-5k-v22.bin'))
assert.deepEqual([...previous.subarray(-5)],[2,35,2,3,20])
const tail=rows[index++]
assert.deepEqual([tail.start,tail.size,tail.kind],[pos,1,'settings'])
pos+=tail.size
assert.deepEqual(model.subarray(4725,4827),fs.readFileSync('person/peers22.bin'))
assert.deepEqual(model.subarray(4832),fs.readFileSync('person/overlap24.bin'))
assert.deepEqual([...model.subarray(4914)],[20,55,90])
for(const [size,kind] of [
 [84,'weights'],[8,'weights'],[10,'settings'],[2,'settings'],[3,'settings'],
 [74,'weights'],[8,'weights'],[3,'settings']
]){
 const row=rows[index++]
 assert.deepEqual([row.start,row.size,row.kind],[pos,size,kind])
 pos+=size
}
assert.equal(index,49)
assert.equal(index,rows.length)
assert.deepEqual([pos,total,model.length],[4917,4917,4917])
assert.deepEqual(totals,{weights:4764,settings:144,header:8,reserved:1})
const {html,md}=require('../model-bytes.cjs').describe(model)
for(const {start,size} of rows){
 const end=size===1?'':'〜'+(start+size-1)
 assert.ok(html.includes('<small>位置 '+start+end+'</small>'))
 assert.ok(md.includes('| '+start+end+' |'))
}
assert.ok(md.includes('[重みファイル](release/vision-5k-v24.bin)'))
assert.ok(fs.readFileSync('release/tiny-vision-5k-v24.1.html','utf8').includes(html),'standalone byte table')
assert.ok(fs.readFileSync('README.md','utf8').includes(md),'refresh the README with node model-bytes.cjs')
console.log('Verified all 49 v24 byte ranges, the recovered v20 prefix and both appended classifiers.')
