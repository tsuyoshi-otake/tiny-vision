// Model selection reads development data and the previously trained blobs only.
'use strict'
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs')
const {digest}=require('../wide26/trace.cjs')
const {score,sameBoxes,summarize}=require('../wide26/eval.cjs')
const {reference}=require('../joint29/primary.cjs')
const {compare,report}=require('../full30/eval.cjs')
const {pack,unpack}=require('./codec.cjs')
const {features,keys}=require('./features.cjs')
const {order,decode,select,recover,parse,encode,decide}=require('./detector.cjs')
const defaults={aspect:50,peers:3,margin:100,limit:10}
function* options(special=false){
 for(const shield of [0,120,160,200])
 for(const agreement of shield?[50,60]:[60])
 for(const support of shield?[0,5]:[0])
 for(const blend of [0,30])
 for(const mask of special?[8]:[15,12,8])
 for(const [minimum,overlap] of [[2,30],[1,30],[3,15],[0,30]])
 for(const floor of special?[5,10,15,20,25,30,35,40,45,50,55,60]:[20,25,30,35,40,45,50,55,60])
  yield {...defaults,shield,agreement,support,blend,mask,minimum,overlap,floor}
}
function totals(images,c){
 let tp=0,fp=0,bgFP=0,smallWideTP=0
 for(const r of images){
  const pred=select(r.data,c,r.lite)
  if(pred.length!==r.prev.length||pred.some((b,j)=>{
   const a=r.prev[j]
   return b!==a&&(b.score!==a.score||b.x!==a.x||b.y!==a.y||b.w!==a.w||b.h!==a.h)
  })){
   r.prev=pred
   r.count=sameBoxes(pred,r.data.base)?r.baseCount:score(r.row,pred)
  }
  tp+=r.count.tp;fp+=r.count.fp;bgFP+=r.count.bgFP;smallWideTP+=r.count.smallWideTP
 }
 return {tp,fp,bgFP,smallWideTP,f1:2*tp/(1819+tp+fp)}
}
const cmp=(a,b)=>b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP
function experiment(images,rank,special){
 const params=decode(rank)
 const cache=images.map(r=>{
  const data=order(r.obs,params)
  return {...r,data,lite:recover(data,defaults),prev:data.base,count:r.baseCount}
 })
 const trials=[]
 for(const c of options(special)){
  const trial=totals(cache,c)
  if(special){
   // Measure how many of the extra predictions reach the output, after NMS.
   trial.additions=cache.reduce((n,r)=>n+r.prev.filter(b=>b.score< -1).length,0)
  }
  trials.push({...trial,c})
 }
 trials.sort(cmp)
 const best=trials.find(t=>t.bgFP<=73&&t.tp>=977)
 assert(best)
 const ablations={}
 for(const [name,changes] of Object.entries({
   noVeto:{shield:0},noRefinement:{blend:0},noRanker:{floor:Infinity}})){
  ablations[name]=totals(cache,{...best.c,...changes})
 }
 return {best,unrestricted:trials[0],trials:trials.length,ablations}
}
function main(){
 const [manifest,root,out]=process.argv.slice(2)
 const read=(...s)=>fs.readFileSync(path.join(root,...s))
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819)
 const grids=rows.map(row=>{
  const g=JSON.parse(read('dev',row.id+'.bin'))
  assert.equal(g.id,row.id)
  const base=reference(path.join(root,'base'),row)
  assert(sameBoxes(base,g.original.filter(b=>b.score>=.7)))
  return {row,base,baseCount:score(row,base),g}
 })
 const baseline=summarize(grids.map(x=>x.baseCount))
 assert.deepEqual([baseline.tp,baseline.fp,baseline.bgFP],[977,361,73])
 const trials=[]
 for(const [i,key] of keys.entries()){
  const body=read(key,'body.bin'),hash=digest(body)
  const images=grids.map(r=>{
   assert.equal(r.g.hashes[i],hash)
   return {...r,obs:features(r.g,r.row.width,r.row.height,r.g.side[i])}
  })
  for(const view of [0,1,2])for(const method of ['logistic','pair']){
   const rank=read([key,view,method].join('-')+'.bin')
   const trial=experiment(images,rank,view===2)
   const bytes=pack(body,rank,encode(trial.best.c))
   const result={key,view,method,sha256:digest(bytes),...trial}
   console.error(key,view,method,JSON.stringify(trial.best))
   trials.push({result,bytes,i})
  }
 }
 trials.sort((a,b)=>cmp(a.result.best,b.result.best))
 const {bytes,i,result}=trials[0],{rank,settings}=unpack(bytes)
 assert.deepEqual(parse(settings),result.best.c)
 const outcomes=grids.map(({row,base,g})=>{
  const {control,boxes,lite}=decide({...g,side:[g.side[i]]},row.width,row.height,rank,settings)
  const counts=compare(row,base,control,boxes)
  counts.raw=compare(row,base,lite,boxes)
  return counts
 })
 const metrics=report(outcomes)
 assert.equal(metrics.candidate.f1,result.best.f1)
 fs.writeFileSync(out,bytes,{flag:'wx'})
 console.log(JSON.stringify({sha256:digest(bytes),bytes:bytes.length,
  choices:trials.map(t=>t.result),...metrics},null,2))
}
module.exports={options,defaults}
if(require.main===module)main()
