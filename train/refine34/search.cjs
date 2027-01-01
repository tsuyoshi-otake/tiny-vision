// Cross-fit on calibration photos, then check gains in five development groups.
// Test, check, confirmation and background evaluation photos never enter here.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {stable}=require('../focus33/extract.cjs')
const {read}=require('./cache.cjs')
const {features}=require('./features.cjs')
const {order,prior,additions,output,select,decide}=require('./detector.cjs')
const {pack,unpack,decode}=require('./codec.cjs')
const {measure,summarize:report}=require('./eval.cjs')

const modes=['matched','pooled','shared','noProbe']
const floors=Array.from({length:19},(_,i)=>80-4*i)
function* gates(hybrid=0){
 for(const veto of [0,12,20,28,36,44,52,60])
  for(const protect of veto?[0,80]:[0])
   for(const scope of [0,1,2])for(const minimum of [0,1,2])
    yield {hybrid,veto,protect,scope,minimum,nms:36,floor:floors.at(-1)}
}
const n=()=>({tp:0,fp:0,bgFP:0,addedTP:0,addedFP:0,learnedTP:0,learnedFP:0})
function add(a,b){
 for(const k of Object.keys(a))a[k]+=b[k]
}
function make(data,root,t,split){
 const photos=JSON.parse(fs.readFileSync(path.join(data,split+'.json')))
 assert.equal(photos.length,split==='cal'?1366:617)
 const result=[]
 for(const [id,row] of photos.entries()){
  if(split==='cal'&&row.gt.length&&!row.gt.some(b=>b.standing))continue
  const cache=read(row,root,t,split)
  const base=cache.g.original.filter(b=>b.score>=.7)
  result.push({row,...cache,id,fold:id%5,counts:score(row,base)})
 }
 assert.equal(result.length,split==='cal'?806:617)
 const folds=Array.from({length:5},(_,i)=>summarize(result.filter(r=>r.fold===i).map(r=>r.counts)))
 return {photos:result,baseline:summarize(result.map(r=>r.counts)),folds}
}
const f1=(n,t,f)=>2*t/(n+t+f||1)
function perf(total,priorBase,folds,refs){
 const r={...total,f1:f1(priorBase.people,total.tp,total.fp)}
 r.delta=100*(r.f1-priorBase.f1)
 r.folds=folds.map(({tp,fp},i)=>100*(f1(refs[i].people,tp,fp)-refs[i].f1))
 r.sd=Math.sqrt(r.folds.reduce((t,v)=>t+(v-r.delta)**2,0)/5)
 return r
}
// Every box after the prior scores below -1. The first k additions
// are unchanged for all thresholds admitting at least k boxes.
function sweep(ordered,cohort,c){
 const bins=Array.from({length:5},()=>floors.map(n)),base=Array.from({length:5},n)
 for(const {row,r,fold} of ordered){
  const kept=prior(r,c)
  let a=score(row,kept)
  for(const k of ['tp','fp','bgFP'])base[fold][k]+=a[k]
  for(const item of additions(r,c)){
   const j=floors.findIndex(f=>item.p>=f/100)
   assert(j>=0)
   const b=bins[fold][j]
   kept.push(output(item))
   const after=score(row,kept)
   for(const k of ['tp','fp','bgFP'])b[k]+=after[k]-a[k]
   b.addedTP+=after.tp-a.tp;b.addedFP+=after.fp-a.fp
   if(!item.trusted){b.learnedTP+=after.tp-a.tp;b.learnedFP+=after.fp-a.fp}
   a=after
  }
 }
 return floors.map((floor,j)=>{
  const total=n()
  for(let i=0;i<5;i++){
   add(base[i],bins[i][j])
   add(total,base[i])
  }
  return perf(total,cohort.baseline,base,cohort.folds)
 })
}
function check(ordered,c,expected){
 const a=summarize(ordered.map(({row,r})=>score(row,select(r,c))))
 for(const k of ['tp','fp','bgFP','f1'])assert.equal(a[k],expected[k])
}
function params(t,mode,aux,fold){
 const blob=fs.readFileSync(path.join(t,'heads',mode+'-'+aux+'-'+fold+'.bin'))
 return {blob,...decode(blob)}
}
const cmp=(a,b)=>b.utility-a.utility||b.dev.f1-a.dev.f1||a.dev.bgFP-b.dev.bgFP||a.c.aux-b.c.aux||b.c.floor-a.c.floor
function trial(cohorts,t,mode,aux,hybrid){
 const local=+(mode!=='noProbe')
 const sets=Array.from({length:6},(_,i)=>params(t,mode,aux,i))
 const orderSet=(part,oof)=>part.photos.map(({row,obs,fold})=>({row,fold,r:order(obs,sets[oof?fold:5],!!local)}))
 const train=orderSet(cohorts.cal,true),valid=orderSet(cohorts.dev,false)
 const trials=[]
 for(const gate of gates(hybrid)){
  const a=sweep(train,cohorts.cal,gate),b=sweep(valid,cohorts.dev,gate)
  for(const [i,floor] of floors.entries()){
   const c={...gate,aux,local,floor},cal=a[i],dev=b[i]
   // Mean of the two deltas, penalizing inconsistent gains across groups.
   const utility=(cal.delta+dev.delta)/2-.15*(cal.sd+dev.sd)
   trials.push({c,cal,dev,utility})
  }
 }
 trials.sort(cmp)
 const feasible=trials.filter(({dev,cal})=>dev.bgFP<=cohorts.dev.baseline.bgFP&&
  dev.learnedTP>0&&cal.learnedTP>0&&cal.delta>=0&&dev.delta>=0)
 const best=feasible[0]??null
 const keepTP=feasible.find(r=>r.dev.tp>=cohorts.dev.baseline.tp)??null
 const recover=feasible.find(r=>r.dev.tp>cohorts.dev.baseline.tp&&r.cal.tp>cohorts.cal.baseline.tp)??null
 for(const row of new Set([trials[0],best,keepTP,recover].filter(Boolean))){
  check(train,row.c,row.cal);check(valid,row.c,row.dev)
 }
 return {aux,mode,trials:trials.length,valid:feasible.length,best,keepTP,recover,unconstrained:trials[0]}
}
function main(){
 const [data,root,t,destination,kind]=process.argv.slice(2)
 assert(['plain','hybrid'].includes(kind))
 fs.mkdirSync(destination)
 const cohorts={cal:make(data,root,t,'cal'),dev:make(data,root,t,'dev')}
 const {cal,dev}=cohorts
 const b=dev.baseline
 assert.deepEqual([b.tp,b.fp,b.bgFP,b.fn],[977,361,73,842])
 const results=[]
 for(const aux of [0,1]){
  for(const {photos} of [cal,dev])for(const r of photos)
   r.obs=features(r.g,r.views,r.row.width,r.row.height,r.probe,{aux,local:1})
  for(const mode of modes){
   const v=trial(cohorts,t,mode,aux,+(kind==='hybrid'))
   console.error(mode,aux,JSON.stringify(v.recover??v.best??v.unconstrained))
   results.push(v)
  }
 }
 const brief=o=>({baseline:o.baseline,folds:o.folds})
 const body=fs.readFileSync(path.join(t,'stable','body.bin'))
 assert.equal(digest(body),stable)
 const models=[]
 for(const aux of [0,1]){
  const lines=results.filter(x=>x.aux===aux)
  const policy=['recover','keepTP','best','unconstrained'].find(k=>lines.some(x=>x[k]))
  const pick=lines.filter(x=>x[policy]).sort((a,b)=>cmp(a[policy],b[policy]))[0]
  const {mode}=pick,{c}=pick[policy],rank=params(t,mode,aux,5).blob
  const bytes=pack(body,rank,c),p=unpack(bytes)
  const rows=dev.photos.map(({row,g,views,probe})=>measure(row,decide(g,views,row.width,row.height,probe,p.params,p.c)))
  const stats=report(rows)
  assert.equal(stats.candidate.f1,pick[policy].dev.f1)
  assert.equal(stats.coverage.both.missed,263)
  assert.equal(stats.coverage.onlyNew.missed,51)
  const sha256=digest(bytes)
  models.push({aux,mode,policy,sha256,...pick[policy]})
  fs.writeFileSync(path.join(destination,'model-'+aux+'.bin'),bytes,{flag:'wx'})
  fs.writeFileSync(path.join(destination,'dev-'+aux+'.json'),JSON.stringify({sha256,mode,policy,c,...stats},null,2)+'\n')
 }
 models.sort(cmp)
 const dataOut={cal:brief(cal),dev:brief(dev),trials:results.reduce((s,r)=>s+r.trials,0),results,models}
 console.log(JSON.stringify(dataOut,null,2))
}
module.exports={gates,make,trial,sweep,floors}
if(require.main===module)main()
