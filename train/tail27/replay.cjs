// Search on development images only. Keep legacy-only, side-only and union
// separate so the effect of the learned output can be measured.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const {api}=require('../wide26/trace.cjs')
const {score,summarize,paired}=require('../wide26/eval.cjs')
const {rank,select,pack,unpack,defaults}=require('./detector.cjs')
const {load}=require('./features.cjs')
function prepare(rows,folder,c){
 const coverage={people:0,original:0,legacy:0,side:0,both:0,sideOnly:0}
 const images=rows.map(row=>{
  const grid=load(folder,row,c.hash)
  const ranked=rank(grid,c)
  for(const b of row.gt){
   if(b.h>=75||b.w/b.h<=.37*Math.exp(.6))continue
   const hit=list=>list.some(q=>api.iou(q,b)>=.5)
   const original=hit(grid.original),legacy=hit(grid.legacy),side=hit(grid.side)
   coverage.people++
   coverage.original+=original
   coverage.legacy+=original||legacy
   coverage.side+=side
   coverage.both+=original||legacy||side
   coverage.sideOnly+=side&&!original&&!legacy
  }
  return {row,ranked,baseline:score(row,ranked.base)}
 })
 return {coverage,images}
}
function evaluate(images,c){
 return images.map(({row,ranked,baseline})=>{
  const boxes=select(ranked,c)
  return !c.verify&&boxes.length===ranked.base.length?baseline:score(row,boxes)
 })
}
function* options(){
 for(const floor of [10,15,20,25,30,35,40,45,50,60])
 for(const maximum of [0,75,120])
 for(const overlap of [10,25,35])
 for(const minimum of [0,1,3])
  yield {...defaults,minimum,floor,maximum,overlap}
}
function summary(data){
 const a=summarize(data)
 const {tp,fp,bgFP,smallTP,smallWideTP,f1}=a
 return {tp,fp,bgFP,smallTP,smallWideTP,f1}
}
function experiment(rows,folder,c){
 const {coverage,images}=prepare(rows,folder,c)
 const base=images.map(t=>t.baseline),b=summary(base)
 const oldCfg={...defaults,floor:100},legacy=evaluate(images,oldCfg)
 const old=summary(legacy)
 const trials=[]
 for(const cfg of options()){
  const both=summary(evaluate(images,cfg))
  const side=summary(evaluate(images,{...cfg,peers:255}))
  trials.push({cfg,both,side})
 }
 function choose(key,accept){
  const arr=trials.filter(t=>accept(t[key]))
  arr.sort((a,b)=>b[key].f1-a[key].f1||b[key].tp-a[key].tp||a[key].bgFP-b[key].bgFP)
  return arr[0]||null
 }
 const best=choose('both',a=>a.bgFP<=b.bgFP)
 const active=choose('both',a=>a.bgFP<=b.bgFP&&a.tp>old.tp)
 const selected=active??best
 assert(selected,'No setting satisfied the background limit')
 const counts=evaluate(images,selected.cfg)
 const direct=evaluate(images,{...selected.cfg,peers:255})
 return {hash:c.hash,coverage,tested:trials.length,baseline:b,legacyOnly:old,
   best,bestActive:active,bestDirect:choose('side',a=>a.bgFP<=b.bgFP),
   bestUnrestricted:choose('both',()=>true),bestSmallWide:choose('both',a=>a.smallWideTP>b.smallWideTP),
   settings:selected.cfg,directOnly:summary(direct),selected:paired(base,counts),
   vsLegacy:paired(legacy,counts)}
}
module.exports={prepare,evaluate,experiment,summary}
if(require.main===module){
 const [file,folder,tail,ranker]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(file))
 assert.equal(rows.length,617)
 assert.equal(rows.reduce((n,r)=>n+r.gt.length,0),1819)
 const c=unpack(pack(fs.readFileSync(tail),fs.readFileSync(ranker),defaults))
 console.log(JSON.stringify(experiment(rows,folder,c),null,2))
}
