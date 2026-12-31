// Development diagnostic only. Decompose new coverage by gate and assess
// whether lower thresholds have a net benefit, holding learned weights fixed.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {load}=require('../tail27/features.cjs')
const {unpack,select,rank}=require('./detector.cjs')
const [manifest,dir,filename]=process.argv.slice(2)
const rows=JSON.parse(fs.readFileSync(manifest)),file=fs.readFileSync(filename)
const c=unpack(file)
assert.equal(rows.length,617)
const gates={smallWide:0,newlyCovered:0,passesCount:0,passesOverlap:0,passesScore:0,kept:0}
const all=rows.map(row=>{
 const g=load(dir,row,c.hash),r=rank(g,row.width,row.height,c)
 const result=select(r,c)
 for(const gt of row.gt){
  if(gt.h>=75||gt.w/gt.h<=.37*Math.exp(.6))continue
  gates.smallWide++
  const hit=b=>api.iou(gt,b)>=.5
  if(g.original.some(hit)||g.legacy.some(hit)||!g.side.some(hit))continue
  gates.newlyCovered++
  if(r.base.length<c.minimum)continue
  gates.passesCount++
  const eligible=r.extra.filter(t=>t.source===2&&hit(t.b)&&
   !r.base.some(b=>api.iou(b,t.b)>=c.overlap/100))
  if(!eligible.length)continue
  gates.passesOverlap++
  if(!eligible.some(t=>t.p>=c.add/100))continue
  gates.passesScore++
  gates.kept+=result.some(hit)
 }
 return {r,row}
})
const sweep=[10,15,20,25,30,35,40,45,50,60,100].map(add=>{
 const counts=all.map(({r,row})=>score(row,select(r,{...c,add})))
 const {tp,fp,bgFP,f1,smallWideTP}=summarize(counts)
 return {add,tp,fp,bgFP,f1,smallWideTP}
})
console.log(JSON.stringify({sha256:digest(file),gates,sweep},null,2))
