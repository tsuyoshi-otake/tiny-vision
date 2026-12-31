// Select by development F1 subject to baseline background FP and TP.
// No image from the frozen comparisons is loaded by this command.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {load}=require('../tail27/features.cjs')
const {score,summarize,paired,sameBoxes}=require('../wide26/eval.cjs')
const {pack,unpack,rank,select}=require('./detector.cjs')
function* options(){
 for(const minimum of [1,2,3,4])
 for(const mask of [4,6,7])
 for(const add of [20,25,30,35,40,45,50,55,60])
 for(const overlap of [10,25,35])
 yield {minimum,mask,add,overlap}
}
function evaluate(images,c){
 return images.map(({row,ranked,base})=>{
  const boxes=select(ranked,c)
  return sameBoxes(boxes,ranked.base)?base:score(row,boxes)
 })
}
function trial(rows,folder,id){
 const read=name=>fs.readFileSync(path.join(folder,name+'.bin'))
 const head=read(id),weights=read('rank-'+id)
 const assemble=opt=>pack(head,weights,opt)
 const c=unpack(assemble({minimum:2,mask:7,add:100,overlap:10}))
 const coverage={people:0,original:0,withLegacy:0,withPower:0,onlyPower:0}
 const images=rows.map(row=>{
  const grid=load(path.join(folder,'dev'),row,c.hash)
  const ranked=rank(grid,row.width,row.height,c)
  for(const g of row.gt){
   if(g.h>=75||g.w/g.h<=.37*Math.exp(.6))continue
   const hit=b=>api.iou(g,b)>=.50
   const a=grid.original.some(hit),b=grid.legacy.some(hit),s=grid.side.some(hit)
   coverage.people++;coverage.original+=a;coverage.withLegacy+=a||b
   coverage.withPower+=a||b||s;coverage.onlyPower+=s&&!a&&!b
  }
  return {row,ranked,base:score(row,ranked.base)}
 })
 const base=images.map(t=>t.base),ref=summarize(base)
 const tested=[]
 for(const setting of options()){
  const {tp,fp,bgFP,smallWideTP,f1}=summarize(evaluate(images,setting))
  tested.push({setting,tp,fp,bgFP,smallWideTP,f1})
 }
 tested.sort((a,b)=>b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP)
 const best=tested.find(t=>t.bgFP<=ref.bgFP&&t.tp>ref.tp)
 assert(best)
 const selected=assemble(best.setting)
 const actual=evaluate(images,unpack(selected))
 const disabled=rows.map(row=>{
  const grid=load(path.join(folder,'dev'),row,c.hash)
  const dis=rank({...grid,side:[]},row.width,row.height,c)
  return score(row,select(dis,best.setting))
 })
 const summary={wide:+id,hash:digest(selected),headHash:digest(head),rankHash:digest(weights),
  coverage,trials:tested.length,best,unrestricted:tested[0],
  vsBase:paired(base,actual),vsDisabled:paired(disabled,actual)}
 return {selected,summary}
}
function main(){
 const [manifest,folder,output]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 assert.equal(rows.reduce((s,r)=>s+r.gt.length,0),1819)
 const trials=['0','1.5','5'].map(id=>trial(rows,folder,id))
 trials.sort((a,b)=>b.summary.best.f1-a.summary.best.f1||b.summary.best.tp-a.summary.best.tp)
 const selected=trials[0]
 fs.writeFileSync(output,selected.selected,{flag:'wx'})
 console.log(JSON.stringify({winner:selected.summary.wide,sha256:digest(selected.selected),
  models:trials.map(t=>t.summary)},null,2))
}
if(require.main===module)main()
