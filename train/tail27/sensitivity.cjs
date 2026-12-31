// Development-only sensitivity analysis, never used to repack the models.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {prepare,evaluate,summary}=require('./replay.cjs')
const {unpack}=require('./detector.cjs')
const [file,dir,model]=process.argv.slice(2)
const rows=JSON.parse(fs.readFileSync(file)),c=unpack(fs.readFileSync(model))
assert.equal(rows.length,617)
const {images}=prepare(rows,dir,c)
const out=[]
for(const minimum of [3,0])for(const overlap of [10,35])for(const floor of [50,30,20,10,5,1]){
 const settings={...c,overlap,minimum,floor}
 out.push({floor,minimum,overlap,...summary(evaluate(images,settings))})
}
console.log(JSON.stringify(out,null,2))
