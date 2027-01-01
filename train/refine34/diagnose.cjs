// Development-only error analysis after model selection. The detector never
// sees an annotation. Change only the last acceptance threshold.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest,api}=require('../wide26/trace.cjs')
const {hits}=require('../joint29/eval.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {order,select,unpack}=require('./detector.cjs')
const {features}=require('./features.cjs')
const {make}=require('./search.cjs')

function inspect(data,root,t){
 const model=fs.readFileSync(path.join(__dirname,'vision-refine.bin'))
 const {params,c}=unpack(model)
 assert.equal(c.scope,2)
 const {photos}=make(data,root,t,'dev')
 const cohorts=photos.map(({row,g,views,probe,counts})=>{
  const obs=features(g,views,row.width,row.height,probe,c)
  const r=order(obs,params),base=hits(row,obs.base,counts)
  const before=select(r,{...c,floor:101})
  const n=score(row,before),existing=hits(row,before,n)
  const targets=[]
  for(const [i,gt] of row.gt.entries()){
   if(base.has(i))continue
   if(![g.legacy,g.side[0]].every(group=>group.some(b=>api.iou(gt,b)>=.5)))continue
   const items=r.extra.filter(q=>q.src===2&&api.iou(q.b,gt)>=.5&&
    !before.some(b=>api.iou(b,q.b)>=c.nms/100))
   targets.push({i,recovered:existing.has(i),eligible:items.length>0,
    probability:Math.max(-1,...items.map(q=>q.p))})
  }
  return {row,r,before,n,existing,targets}
 })
 const targets=cohorts.flatMap(r=>r.targets)
 assert.equal(targets.length,263)
 const priorCounts=summarize(cohorts.map(r=>r.n))
 function check(floor){
  let addedBoth=0,duplicate=0,near=0,weak=0,empty=0,ignored=0
  const counts=cohorts.map(({row,r,before,existing,targets})=>{
   const boxes=select(r,{...c,floor}),n=score(row,boxes)
   const taken=hits(row,boxes,n)
   addedBoth+=targets.filter(t=>!t.recovered&&taken.has(t.i)).length
   // Follow the same greedy ordering as score(), including equal-IoU ties.
   const used=new Set(existing)
   for(const b of boxes.slice(before.length)){
    let best=.5,i=-1
    const overlaps=row.gt.map(g=>api.iou(b,g))
    overlaps.forEach((u,j)=>{if(!used.has(j)&&u>=best){best=u;i=j}})
    if(i>=0){used.add(i);continue}
    if(row.ignore.some(g=>api.iou(b,g)>=.5)){ignored++;continue}
    const max=Math.max(0,...overlaps)
    if(max>=.5)duplicate++
    else if(max>=.3)near++
    else if(row.gt.length)weak++
    else empty++
   }
   assert.deepEqual(used,taken)
   return n
  })
  const {tp,fp,f1}=summarize(counts)
  assert.equal(duplicate+near+weak+empty,fp-priorCounts.fp)
  return {floor,tp,fp,f1,addedTP:tp-priorCounts.tp,addedFP:fp-priorCounts.fp,addedBoth,
   failedMatches:{duplicate,near,weak,empty},ignored}
 }
 const sweep=[c.floor,40,30,20,10,5,1].map(check)
 return {sha256:digest(model),beforeLearned:priorCounts,shared:targets.length,
  priorHits:targets.filter(t=>t.recovered).length,
  eligible:targets.filter(t=>!t.recovered&&t.eligible).length,
  aboveFloor:targets.filter(t=>!t.recovered&&t.probability>=c.floor/100).length,sweep}
}
if(require.main===module)console.log(JSON.stringify(inspect(...process.argv.slice(2)),null,2))
