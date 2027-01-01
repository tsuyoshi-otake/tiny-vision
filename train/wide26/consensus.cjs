// Require agreement across different sources, not several hits in one view.
// In this mode the seven bytes store a score floor, two IoUs, minimum height
// for verification, protected score, alignment tolerance and stream mask.
'use strict'
const {api}=require('./trace.cjs')
function consensus(ranked,c){
 const views=Array.from({length:7},()=>[])
 for(const r of ranked)views[r.source].push(r)
 const primary=views[0].filter(r=>r.b.score>=.7)
 const overlap=c.nms/100,alignment=c.align/100
 const kept=[]
 for(const {b} of primary){
  // Do not veto small people just because they disappear after resampling.
  if(b.h>=c.minimum&&b.score<c.protect/50){
   const support=views.slice(2,6).filter(v=>v.some(t=>api.iou(t.b,b)>=c.vote/100))
   if(support.length<2)continue
  }
  kept.push({...b,score:1+b.score})
 }
 const additions=[]
 for(const r of views.slice(1,5).flat()){
  const {b,source,z}=r,score=1/(1+Math.exp(-z))
  if(b.score<.7||score<c.threshold/100||primary.some(a=>api.iou(a.b,b)>=overlap))continue
  if(!kept.some(a=>Math.abs(a.h/b.h-1)<1.5*alignment&&Math.abs(a.y-b.y)<alignment*b.h))continue
  const votes=views.filter((v,i)=>i!==source&&v.some(t=>t.b.score>=.7&&api.iou(t.b,b)>=c.vote/100))
  if(votes.length>=2)additions.push({...b,score})
 }
 for(const b of additions.sort((a,b)=>b.score-a.score))
  if(!kept.some(a=>api.iou(a,b)>=overlap))kept.push(b)
 return kept
}
module.exports={consensus}
