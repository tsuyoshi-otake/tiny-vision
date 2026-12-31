'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const {pack,unpack,select}=require('./detector.cjs')
const data=fs.readFileSync(path.join(__dirname,'vision-5k-wide.bin'))
const model=unpack(data)
function row(source,x,h=120,score=.9,z=0){
 return {source,z,b:{x,y:10,w:40,h,score,label:'person'}}
}
test('the selected configuration and scorer reproduce the shipped research bytes',()=>{
 const cfg=require('./settings.json')
 assert.equal(model.consensus,true)
 assert.deepEqual(pack(model.head,data.subarray(4869,4996),cfg),data)
 assert.throws(()=>pack(model.head,data.subarray(4869,4996),{...cfg,align:0}))
})
test('large weak boxes require support from two distinct sources',()=>{
 const weak=row(0,0)
 assert.equal(select([weak,row(3,0),row(3,1)],model).length,0)
 assert.equal(select([weak,row(3,0),row(4,1)],model).length,1)
 assert.equal(select([row(0,0,99)],model).length,1)
 assert.equal(select([row(0,0,100)],model).length,0)
 assert.equal(select([row(0,0,100,2)],model).length,1)
})
test('recovery requires a neighbor, independent votes, a valid score and NMS',()=>{
 const seed=row(0,0,120,2.2),extra=row(1,64),other=row(2,64),third=row(6,64)
 assert.equal(select([extra,other,third],model).length,0)
 assert.equal(select([seed,extra,other],model).length,1)
 assert.equal(select([seed,extra,other,third],model).length,2)
 assert.equal(select([seed,extra,row(5,64),third],model).length,2)
 assert.equal(select([seed,{...extra,z:-10},row(5,64),third],model).length,1)
 assert.equal(select([seed,row(1,3),row(2,3),row(6,3)],model).length,1)
 const boxes=select([seed,extra,other,third],model)
 assert(boxes[0].score>boxes[1].score)
})
