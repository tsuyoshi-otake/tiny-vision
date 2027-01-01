// Distinguish potential coverage from executable gates. As for wide26,
// coverage is per GT before matching, not a recall or a set of detections.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {score,summarize,sameBoxes}=require('../wide26/eval.cjs')
const {load}=require('./features.cjs')
const {rank,select,unpack}=require('./detector.cjs')
const [manifest,folder,model,lite]=process.argv.slice(2)
const c=unpack(fs.readFileSync(model)),k=unpack(fs.readFileSync(lite))
const rows=JSON.parse(fs.readFileSync(manifest))
assert.equal(rows.length,617)
const groups={all:[],noDirect:[],noLegacy:[],lite:[],base:[]}
const unique={beforeGates:0,afterCount:0,afterOverlap:0,afterScoreAndOverlap:0,afterNms:0}
let allowed=0,evaluated=0,people=0,all=0,gate=0,eligible=0,sideOnly=0,pass=0
for(const row of rows){
 const data=load(folder,row,c.hash),r=rank(data,c)
 const {base}=r
 const ok=base.length>=c.minimum
 const visit=ok||base.some(b=>b.score<c.protect/100&&b.w/b.h>=c.aspect/100)
 const out=select(r,c)
 allowed+=ok
 evaluated+=visit
 assert(sameBoxes(out,visit?select(r,c):base))
 const fast=select(r,k)
 assert(sameBoxes(fast,select(r,{...c,verify:false,minimum:Infinity})))
 groups.base.push(score(row,base))
 groups.all.push(score(row,out))
 groups.noDirect.push(score(row,select(r,{...c,minimum:Infinity})))
 groups.noLegacy.push(score(row,select(r,{...c,peers:255})))
 groups.lite.push(score(row,fast))
 for(const b of row.gt){
  if(b.h>=75||b.w/b.h<=.37*Math.exp(.6))continue
  const hit=a=>api.iou(b,a)>=.5
  const primary=data.original.some(hit),old=data.legacy.some(hit),side=data.side.some(hit)
  if(side&&!old&&!primary){
   unique.beforeGates++
   if(ok){
    unique.afterCount++
    const useful=r.items.filter(t=>hit(t.b)&&!base.some(a=>api.iou(a,t.b)>=c.overlap/100))
    unique.afterOverlap+=useful.length>0
    unique.afterScoreAndOverlap+=useful.some(t=>t.p>=c.floor/100)
    unique.afterNms+=out.some(hit)
   }
  }
  people++
  all+=primary||old||side
  gate+=primary||(visit&&(old||side))
  eligible+=primary||(ok&&(old||side))
  sideOnly+=ok&&side&&!old&&!primary
  pass+=ok&&r.items.some(t=>t.p>=c.floor/100&&hit(t.b))
 }
}
const metrics=Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,summarize(v)]))
console.log(JSON.stringify({images:rows.length,gateParity:true,liteParity:true,allowed,evaluated,
 smallWide:{unique,people,all,gate,eligible,sideOnly,sidePassScore:pass},metrics},null,2))
