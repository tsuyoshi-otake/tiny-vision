// Search on development images only. Scores below -1 are append-only in
// descending order, so a detection contributes to all lower cutoffs.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {features,cached}=require('./features.cjs')
const {order,select,decide,appendedScore}=require('./detector.cjs')
const {defaults,stable}=require('./extract.cjs')
const {pack,unpack,decode}=require('./codec.cjs')
const {measure,summarize:report}=require('./eval.cjs')

const strategies=['plain','contrast','novel','hard','group']
const limits=[10,20,30,35]
const floors=Array.from({length:39},(_,i)=>80-i*2)
const cmp=(a,b)=>b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP||a.c.view-b.c.view||b.c.floor-a.c.floor
function* gates(view){
 for(const [protect,agreement,vote] of [[0,60,0],[120,60,0],[160,60,0],[200,60,0],
       [160,50,1],[200,45,1],[200,50,1],[200,55,1]])
  for(const overlap of limits)
   yield {...defaults,view,protect,aspect:50,agreement,vote,overlap,nms:36,minimum:0,floor:floors.at(-1)}
}
function start(){return {tp:0,fp:0,bgFP:0,rankTP:0,rankFP:0,novel:0}}
function merge(a,b){
 for(const k of Object.keys(a))a[k]+=b[k]
}
function sweep(cache,c){
 const people=cache.reduce((sum,r)=>sum+r.row.gt.length,0)
 const changes=Array.from({length:4},()=>floors.map(start)),prior=start()
 for(const {row,r,targets} of cache){
  const boxes=select(r,c)
  const kept=boxes.filter(b=>b.score>=-1)
  let before=score(row,kept)
  prior.tp+=before.tp;prior.fp+=before.fp;prior.bgFP+=before.bgFP
  if(boxes.length===kept.length)continue
  const bin=changes[Math.min(3,r.base.length)]
  let prev=0
  for(const b of boxes.slice(kept.length)){
   // Reuse the original probability, not a rounded output score.
   const u=r.ranked.find(t=>t.b.x===b.x&&t.b.y===b.y&&t.b.w===b.w&&t.b.h===b.h&&appendedScore(t.p)===b.score)
   assert(u)
   const index=floors.findIndex(f=>u.p>=f/100)
   assert(index>=0)
   kept.push(b)
   const now=score(row,kept),out=bin[index]
   out.tp+=now.tp-before.tp;out.fp+=now.fp-before.fp;out.bgFP+=now.bgFP-before.bgFP
   if(targets.length){
    const found=hits(row,kept,now)
    const n=targets.filter(i=>found.has(i)).length
    out.novel+=n-prev
    prev=n
   }
   before=now
  }
 }
 const trials=[]
 const rolling=floors.map(start)
 for(let m=3;m>=0;m--){
  const a={...prior}
  for(const [j,floor] of floors.entries()){
   merge(rolling[j],changes[m][j])
   merge(a,rolling[j])
   const {tp,fp,bgFP,novel}=a
   trials.push({c:{...c,minimum:m,floor},tp,fp,bgFP,rankTP:tp-prior.tp,rankFP:fp-prior.fp,
    novel,f1:2*tp/(people+tp+fp||1)})
  }
 }
 return trials
}
function dataset(rows,root,useViews){
 const data=rows.map(row=>{
  const {g,views}=cached(root,'dev',row,stable,useViews)
  const base=g.original.filter(b=>b.score>=.7)
  const counts=score(row,base),found=hits(row,base,counts)
  const targets=[]
  for(const [i,person] of row.gt.entries()){
   const hit=b=>api.iou(person,b)>=.5
   if(!found.has(i)&&g.side[0].some(hit)&&!g.legacy.some(hit))targets.push(i)
  }
  return {row,g,views,targets,counts}
 })
 const b=summarize(data.map(r=>r.counts))
 assert.deepEqual([b.images,b.people,b.tp,b.fp,b.bgFP],[617,1819,977,361,73])
 assert.equal(data.reduce((n,r)=>n+r.targets.length,0),51)
 return data
}
function search(data,root,view){
 const cache=data.map(r=>({...r,obs:features(r.g,r.row.width,r.row.height,r.views,view)}))
 return strategies.map(key=>{
  const rank=fs.readFileSync(path.join(root,key+'-'+view+'.bin')),params=decode(rank)
  const images=cache.map(r=>({...r,r:order(r.obs,params,defaults)}))
  const all=Array.from(gates(view)).flatMap(c=>sweep(images,c)).sort(cmp)
  const allowed=all.filter(a=>a.tp>=977&&a.bgFP<=73&&a.rankTP>0)
  const best=allowed[0]??null
  const unique=allowed.find(a=>a.novel>0)??null
  if(best){
   const checked=summarize(images.map(({row,r})=>score(row,select(r,best.c))))
   for(const k of ['tp','fp','bgFP','f1'])assert.equal(checked[k],best[k])
  }
  console.error(view,key,JSON.stringify(best))
  return {key,view,trials:all.length,rankSHA256:digest(rank),best,unique,unrestricted:all[0]}
 })
}
function main(){
 const [manifest,root,dest,...masks]=process.argv.slice(2)
 const views=masks.map(Number)
 assert(views.length&&views.every(n=>Number.isInteger(n)&&n>=0&&n<4))
 const body=fs.readFileSync(path.join(root,'stable/body.bin'))
 assert.equal(digest(body),stable)
 const rows=JSON.parse(fs.readFileSync(manifest)),data=dataset(rows,root,views.some(Boolean))
 const choices=views.flatMap(view=>search(data,root,view))
 const valid=choices.filter(a=>a.best).sort((a,b)=>cmp(a.best,b.best))
 assert(valid.length)
 const winner=valid[0]
 const rank=fs.readFileSync(path.join(root,winner.key+'-'+winner.view+'.bin'))
 const bytes=pack(body,rank,winner.best.c),{params,c}=unpack(bytes)
 const counts=data.map(({row,g,views})=>measure(row,decide(g,row.width,row.height,views,params,c)))
 const metrics=report(counts)
 assert.equal(metrics.candidate.f1,winner.best.f1)
 assert.equal(metrics.ranker.tp,winner.best.rankTP)
 assert.equal(metrics.ranker.fp,winner.best.rankFP)
 const record={key:winner.key,c,bytes:bytes.length,sha256:digest(bytes),
  trials:choices.reduce((n,r)=>n+r.trials,0),choices,...metrics}
 fs.writeFileSync(dest,bytes,{flag:'wx'})
 console.log(JSON.stringify(record,null,2))
}
module.exports={gates,sweep,dataset,search}
if(require.main===module)main()
