// Use the winning auxiliary projection, verifier and settings without
// changing the release B5 or original head. Neither network is re-fitted.
'use strict'
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
const {load}=require('../tail27/features.cjs')
const {digest}=require('../wide26/trace.cjs')
const {sameBoxes}=require('../wide26/eval.cjs')
const {evaluate}=require('../tail27/eval.cjs')
const {identity,summary}=require('./eval.cjs')
const {reference}=require('./primary.cjs')
const {unpack,prepare,select}=require('./detector.cjs')
const [manifest,folder,file]=process.argv.slice(2)
const bytes=fs.readFileSync(file),c=unpack(bytes)
const rows=JSON.parse(fs.readFileSync(manifest))
assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819)
const id=JSON.parse(fs.readFileSync(path.join(folder,'primary.json'))).chosen
const results=rows.map(row=>{
 const base=reference(path.join(folder,'base'),row)
 const get=(dir,key)=>prepare(load(path.join(folder,dir),row,key),row.width,row.height,c)
 const frozen=get('frozen','frozen-'+c.hash)
 assert(sameBoxes(frozen.base,base),'Frozen baseline mismatch '+row.id)
 const out={base,control:select(frozen,c),boxes:select(get('dev-'+id,c.hash),c)}
 const counts=evaluate(row,out)
 counts.kept=identity(row,out,counts)
 counts.changed=!sameBoxes(out.control,out.boxes)
 return counts
})
console.log(JSON.stringify({hash:digest(bytes),controlDescription:'B5 and original head frozen, same side head and selection',
 ...summary(results)},null,2))
