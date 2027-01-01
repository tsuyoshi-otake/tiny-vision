// Conditional upper bounds: keep all primary boxes as scored, then pretend
// we can perfectly identify true supplements. Ignore new-vs-new suppression.
// This is a development diagnostic only. It cannot be used for inference.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {score}=require('../wide26/eval.cjs')
const {load}=require('./features.cjs')
const {rank,unpack}=require('./detector.cjs')
function missed(row,base){
 const free=new Set(row.gt)
 for(const b of base.slice().sort((a,b)=>b.score-a.score)){
  let best=.5,chosen
  for(const g of free){
   const iou=api.iou(b,g)
   if(iou>=best){chosen=g;best=iou}
  }
  if(chosen)free.delete(chosen)
 }
 assert.equal(row.gt.length-free.size,score(row,base).tp)
 return [...free]
}
// Maximum one-to-one matching of GTs still available after primary matching.
function maximum(gt,boxes){
 const edges=gt.map(g=>boxes.map((b,i)=>api.iou(b,g)>=.5?i:-1).filter(i=>i>=0))
 const taken=new Map()
 function visit(i,seen){
  for(const j of edges[i]){
   if(seen.has(j))continue
   seen.add(j)
   if(!taken.has(j)||visit(taken.get(j),seen)){
    taken.set(j,i)
    return true
   }
  }
  return false
 }
 for(let i=0;i<gt.length;i++)visit(i,new Set())
 return taken.size
}
function diagnose(rows,dir,c){
 const counts={all:0,withMinimum:0,afterOverlap:0,afterScore:0}
 let n=0,tp=0,fp=0
 for(const row of rows){
  const g=load(dir,row,c.hash)
  const {base,old,items}=rank(g,c)
  const a=score(row,base),gt=missed(row,base)
  n+=a.people;tp+=a.tp;fp+=a.fp
  counts.all+=maximum(gt,old.concat(g.side))
  if(base.length<c.minimum)continue
  counts.withMinimum+=maximum(gt,old.concat(g.side))
  const far=b=>!base.some(a=>api.iou(a,b)>=c.overlap/100)
  counts.afterOverlap+=maximum(gt,old.concat(g.side).filter(far))
  counts.afterScore+=maximum(gt,old.filter(b=>b.score>=-c.legacy/100)
    .concat(items.filter(v=>v.p>=c.floor/100).map(v=>v.b)).filter(far))
 }
 const bounds={}
 for(const [k,possible] of Object.entries(counts)){
  bounds[k]={possible,maxTP:tp+possible,maxF1:2*(tp+possible)/(n+tp+possible+fp)}
 }
 return {images:rows.length,n,tp,fp,extraTPFor65:Math.ceil(65*(n+fp)/135)-tp,bounds}
}
module.exports={missed,maximum,diagnose}
if(require.main===module){
 const [file,folder,model]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(file))
 assert.equal(rows.length,617)
 const cfg=unpack(fs.readFileSync(model))
 assert(cfg.verify&&cfg.minimum===cfg.peers&&cfg.overlap===cfg.limit&&cfg.maximum===0)
 console.log(JSON.stringify(diagnose(rows,folder,cfg),null,2))
}
