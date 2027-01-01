// Compare the public table with actual reads of the shipped v25 decoder.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const model=fs.readFileSync('release/vision-5k-v25.bin')
const source=fs.readFileSync('release/tiny-vision-5k-v25.3.js','utf8')
const expand=Function('module',source+';return expand25')()
const {layout,describe}=require('../model-bytes.cjs')
const {rows,total,totals,expandedSize}=layout(model)
const settings=[10,12,13,14,17,30,31,33,35,36,39,40,43,44,45,48]
let pos=0,index=0
const raw=Buffer.from(expand(model,(i,start,size)=>{
 assert.equal(i,index++)
 assert.equal(start,pos)
 const kind=i===0?'header':i===11?'reserved':settings.includes(i)?'settings':'weights'
 const row=rows[i]
 assert.deepEqual([row.start,row.size,row.kind],[start,size,kind],row.label)
 pos+=size
}))
assert.deepEqual([index,rows.length,expandedSize,raw.length],[49,49,5334,5334])
assert.deepEqual([pos,total,model.length],[4805,4805,4805])
assert.deepEqual(totals,{weights:4658,settings:138,header:8,reserved:1})
assert.deepEqual(require('../pack25.cjs')(raw),model)
for(const [name,start,end] of [
 ['stage',0,1887],['score',2325,2393],['detail',2393,3020],['deltas18',3045,4201],
 ['rank',4201,4531],['head',4531,4903],['vote17',4928,4929],['far17',4933,4987],
 ['filter20',4991,5138],['peers22',5142,5244],['overlap24',5249,5334]
])assert.deepEqual(raw.subarray(start,end),fs.readFileSync('person/'+name+'.bin'),name)
assert.deepEqual([...raw.subarray(5134,5142)],[60,20,2,170,75,100,30,40])
assert.deepEqual([...raw.subarray(5244,5249)],[2,35,2,3,20])
assert.deepEqual([...raw.subarray(5331)],[20,55,90])

const {html,md}=describe(model)
for(const {label,start,size,description} of rows){
 const range=start+(size===1?'':'〜'+(start+size-1))
 assert.ok(html.includes(label+'<small>位置 '+range+'</small></th><td>'+size+' B</td><td>'+description+'</td>'))
 assert.ok(md.includes('| '+range+' | '+label+' | '+size+' B | '+description+' |'))
}
assert.ok(md.includes('[重みファイル](release/vision-5k-v25.bin)'))
assert.ok(fs.readFileSync('release/tiny-vision-5k-v25.3.html','utf8').includes(html),'standalone byte table')
const next=fs.readFileSync('release/vision-5k-v26.bin')
assert.deepEqual(next.subarray(0,4805),model)
const t=layout(next)
assert.deepEqual(t.totals,{weights:4815,settings:168,header:16,reserved:1})
assert.deepEqual(t.rows.slice(49).map(r=>[r.start,r.size]),
 [[4805,4],[4809,30],[4839,30],[4869,127],[4996,4]])
assert.equal(t.total,5000)
const v26=describe(next)
assert.ok(fs.readFileSync('release/tiny-vision-5k-v26.2.html','utf8').includes(v26.html))
assert.ok(fs.readFileSync('README.md','utf8').includes(v26.md),'refresh the README with node model-bytes.cjs')
console.log('Verified all 49 v25 and 54 v26 byte ranges and the reconstructed model components.')
