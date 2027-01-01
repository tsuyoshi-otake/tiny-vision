// Development diagnostics only. The detector never receives the annotations.
// node train/focus33/funnel.cjs data/dev.json CACHE train/focus33/vision-focus.bin
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize,sameBoxes}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {unpack}=require('./codec.cjs')
const {prepare,select}=require('./detector.cjs')
const {cached}=require('./features.cjs')
const stable=require('../direct32/results/training.json').training.stable.at(-1).sha256
const previous=require('../direct32/results/dev.json').choices.filter(x=>x.key==='stable')

function collect(row,root,params,c){
 const {g,views}=cached(root,'dev',row,stable,!!c.view)
 assert.equal(g.side.length,1)
 const r=prepare(g,row.width,row.height,views,params,c)
 assert(sameBoxes(r.base,g.original.filter(b=>b.score>=.7)))
 const base=score(row,r.base),lite=score(row,r.lite)
 const released=hits(row,r.base,base)
 const prior=select(r,{...c,floor:Infinity}),before=score(row,prior)
 const already=hits(row,prior,before)
 const eligible=r.ranked.filter(t=>t.overlap<c.overlap/100&&
  !prior.some(b=>api.iou(b,t.b)>=c.nms/100))
 const targets=[]
 let legacy=0
 for(const [i,gt] of row.gt.entries()){
  if(released.has(i))continue
  const covers=b=>api.iou(b,gt)>=.5
  const old=g.legacy.some(covers)
  legacy+=+old
  if(!g.side[0].some(covers))continue
  // A single candidate may cover multiple GTs here. Only the final
  // detection counts below use the score-ordered one-to-one matcher.
  const scores=eligible.filter(t=>covers(t.b)).map(t=>t.p)
  assert(scores.every(Number.isFinite))
  targets.push({i,onlyDirect:!old,absentFromAll:!old&&!g.a.some(covers)&&!g.original.some(covers),
   smallWide:gt.h<75&&gt.w/gt.h>.37*Math.exp(1.35/2.25),best:Math.max(-1,...scores)})
 }
 return {row,r,base,lite,before,already,legacy,targets}
}

function counters(){
 return {covered:0,afterPeers:0,afterOverlap:0,aboveFloor:0,matchedBeforeRanker:0,
  matchedByRanker:0,matchedFinal:0}
}

function measure(images,c){
 const groups={all:counters(),onlyDirect:counters(),absentFromAll:counters(),smallWide:counters()}
 const totals=images.map(({row,r,already,targets})=>{
  const pred=select(r,c),counts=score(row,pred)
  const found=hits(row,pred,counts)
  for(const t of targets){
   for(const [name,group] of Object.entries(groups)){
    if(name!=='all'&&!t[name])continue
    group.covered++
    group.matchedBeforeRanker+=+already.has(t.i)
    group.matchedFinal+=+found.has(t.i)
    group.matchedByRanker+=+(found.has(t.i)&&!already.has(t.i))
    if(r.base.length<c.minimum)continue
    group.afterPeers++
    if(t.best<0)continue
    group.afterOverlap++
    if(t.best>=c.floor/100)group.aboveFloor++
   }
  }
  return counts
 })
 const {tp,fp,fn,bgFP,smallWideTP,f1}=summarize(totals)
 return {minimum:c.minimum,floor:c.floor,tp,fp,fn,bgFP,smallWideTP,f1,groups}
}

function count(rows,root,bytes){
 const {body,params,c}=unpack(bytes)
 assert.equal(digest(body),stable)
 assert.equal(rows.length,617)
 assert.equal(new Set(rows.map(r=>r.id)).size,rows.length)
 const images=rows.map(row=>collect(row,root,params,c))
 const baseline=summarize(images.map(a=>a.base))
 const lite=summarize(images.map(a=>a.lite))
 const noRanker=summarize(images.map(a=>a.before))
 const legacy=images.reduce((n,x)=>n+x.legacy,0)
 const selected=measure(images,c)
 const {all,onlyDirect,absentFromAll,smallWide}=selected.groups
 // These references were recorded before the new scoring model was trained.
 assert.deepEqual([baseline.people,baseline.tp,baseline.fp,baseline.fn,legacy],[1819,977,361,842,303])
 assert.deepEqual([all.covered,onlyDirect.covered,absentFromAll.covered,smallWide.covered],[314,51,34,44])
 const floors=[...new Set([100,60,50,40,30,25,20,15,10,5,2,1,0,c.floor])].sort((a,b)=>b-a)
 const sensitivity=[...new Set([c.minimum,0])].flatMap(minimum=>
  floors.map(floor=>measure(images,{...c,minimum,floor})))
 return {sha256:digest(bytes),bodySHA256:stable,images:rows.length,
  missed:baseline.fn,legacyBCovered:legacy,baseline,lite,noRanker,
  previousStableRecorded:{best:previous[0].best,sideOnly:previous.find(t=>t.view===2).best},
  selected,sensitivity}
}
module.exports={count}
if(require.main===module){
 const [manifest,root,file]=process.argv.slice(2)
 console.log(JSON.stringify(count(JSON.parse(fs.readFileSync(manifest)),root,fs.readFileSync(file)),null,2))
}
