// Compare every published range against bytes actually consumed by the adaptive decoder.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const model=fs.readFileSync('release/vision-5k-v21.bin')
const {rows,total,totals}=require('../model-bytes.cjs').layout(model)
const pack=require('../pack21.cjs')
let pos=0,index=0
const original=fs.readFileSync('release/vision-5k-v20.bin')
const core=model.subarray(0,-3)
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
assert.deepEqual([...model.subarray(4717)],[60,20,2,170,75,100,30])
assert.equal(index,40)
assert.equal(index,rows.length)
assert.deepEqual([pos,total,model.length],[4724,4724,4724])
assert.deepEqual(totals,{weights:4590,settings:125,header:8,reserved:1})
const {html,md}=require('../model-bytes.cjs').describe(model)
for(const {start,size} of rows){
 const end=size===1?'':'〜'+(start+size-1)
 assert.ok(html.includes('<small>位置 '+start+end+'</small>'))
 assert.ok(md.includes('| '+start+end+' |'))
}
assert.ok(fs.readFileSync('release/tiny-vision-5k-v21.1.html','utf8').includes(html),'standalone byte table')
assert.ok(fs.readFileSync('README.md','utf8').includes(md),'refresh the README with node model-bytes.cjs')
console.log('Verified all 40 v21 byte ranges, the recovered v20 prefix and seven guard settings.')
