// Geometry-only audit. Count distinct v25.3 misses before any ranker.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {hits}=require('../joint29/eval.cjs')
const {dataset}=require('./choose.cjs')
function coverage(rows,root){
 const samples=dataset(rows,root,true)
 const records=[]
 for(const {row,targets,counts,g,views} of samples){
  const base=g.original.filter(b=>b.score>=.7),assigned=hits(row,base,counts)
  for(const [index,person] of row.gt.entries()){
   if(assigned.has(index))continue
   const match=b=>api.iou(b,person)>=.5
   const candidates=g.side[0].filter(match)
   if(!candidates.length)continue
   const overlap=Math.min(...candidates.map(b=>Math.max(0,...base.map(q=>api.iou(b,q)))))
   const aux=views.map(v=>v.some(match))
   const corroborated=views.flat().some(b=>match(b)&&b.score>=.7)
   records.push({novel:targets.includes(index),peers:base.length,overlap,aux,corroborated})
  }
 }
 function count(r){
  const gates=[0,1,2,3].map(minimum=>{
   const kept=r.filter(x=>x.peers>=minimum)
   return {minimum,beforeOverlap:kept.length,
    below15:kept.filter(x=>x.overlap<.15).length,below35:kept.filter(x=>x.overlap<.35).length}
  })
  return {people:r.length,smallView:r.filter(x=>x.aux[0]).length,warpedView:r.filter(x=>x.aux[1]).length,
    either:r.filter(x=>x.aux.some(Boolean)).length,
    corroboratedAtReleaseThreshold:r.filter(x=>x.corroborated).length,gates}
 }
 assert.equal(records.length,314)
 return {all:count(records),onlyDirect:count(records.filter(x=>x.novel))}
}
if(require.main===module){
 const [manifest,root]=process.argv.slice(2)
 console.log(JSON.stringify(coverage(JSON.parse(fs.readFileSync(manifest)),root),null,2))
}
