// Select a consensus setting on the development cache only.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {unpack,pack,select}=require('./detector.cjs')
const {load}=require('./replay.cjs')
const {score,summarize,paired}=require('./eval.cjs')
const [file,folder,head,rank,ratio='74',mask='127']=process.argv.slice(2)
const read=fs.readFileSync
const rows=JSON.parse(read(file))
assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819)
const model=unpack(pack(read(head),read(rank),{mask:+mask,ratio:+ratio}))
const images=rows.map(row=>load(folder,row,model))
const base=images.map(t=>score(t.row,t.base)),budget=summarize(base)
const evaluate=c=>images.map(t=>score(t.row,select(t.ranked,c)))
const grid=[]
for(const threshold of [5,15,25,35,45,55])
for(const nms of [30,35])
for(const vote of [50,60])
for(const protect of [75,100])
for(const align of [20,30,40]){
 const config={consensus:true,ratio:+ratio,mask:+mask,threshold,nms,vote,minimum:100,protect,align}
 const {tp,fp,bgFP,f1}=summarize(evaluate(config))
 grid.push({config,tp,fp,bgFP,f1})
}
grid.sort((a,b)=>b.f1-a.f1||a.bgFP-b.bgFP)
const chosen=grid.find(v=>v.bgFP<=budget.bgFP)
assert(chosen,'No consensus setting met the background limit')
console.log(JSON.stringify({tested:grid.length,bestUnconstrained:grid[0],config:chosen.config,
 selected:paired(base,evaluate(chosen.config))},null,2))
