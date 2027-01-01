// Replay on development only. Never read the fixed evaluation ledgers here.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const {digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {compare,report}=require('./eval.cjs')
const {features,load}=require('./features.cjs')
const {order,select,encode,decode,parse,gate}=require('./detector.cjs')
const {pack,unpack}=require('./codec.cjs')
const read=(folder,f)=>fs.readFileSync(path.join(folder,f))
function* grid(view){
 for(const peers of [0,3])
 for(const mask of view?[7,39,63]:[7,31])
 for(const overlap of [10,25,40])
 for(const nms of [36,48])
 for(const floor of [15,20,25,30,35,40,45,50,55,60,65,70]){
  yield {mask,overlap,nms,floor,view,minimum:0,peers,margin:100,limit:10,suppress:36}
 }
}
function search(images,view){
 const tries=[]
 const defaults=grid(view).next().value
 for(const im of images)im.lite=gate(im.obs,{...defaults,peers:3})
 for(const c of grid(view)){
  const groups=Array.from({length:4},()=>[0,0,0,0])
  for(const {row,before,ordered,lite} of images){
   const boxes=select(ordered,c,c.peers?lite:ordered.base)
   if(boxes.length===ordered.base.length)continue
   const a=score(row,boxes)
   const g=groups[Math.min(3,ordered.base.length)]
   g[0]+=a.tp-before.tp;g[1]+=a.fp-before.fp
   g[2]+=a.bgFP-before.bgFP;g[3]+=a.smallWideTP-before.smallWideTP
  }
  let tp=977,fp=361,bgFP=73,smallWideTP=10
  for(let minimum=3;minimum>=0;minimum--){
   const g=groups[minimum]
   tp+=g[0];fp+=g[1];bgFP+=g[2];smallWideTP+=g[3]
   tries.push({params:{...c,minimum},tp,fp,bgFP,smallWideTP,f1:2*tp/(1819+tp+fp)})
  }
 }
 tries.sort(byF1)
 return {trials:tries.length,best:tries.find(t=>t.bgFP===73),withoutLegacy:tries.find(t=>t.bgFP===73&&!t.params.peers),unrestricted:tries[0]}
}
function byF1(a,b){
 return b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP
}
function evaluate(rows,folder,key,view){
 const body=read(folder,key+'.bin'),hash=digest(body)
 const training=JSON.parse(read(folder,key+'-'+view+'.json'))
 assert(training.body===hash&&training.view===view&&training.key===key)
 const images=rows.map(row=>{
  const {r,e}=load(row,folder,key,'dev',hash,view)
  const obs=features(r,e,row.width,row.height)
  return {obs,row,before:score(row,obs.base)}
 })
 const ref=summarize(images.map(im=>im.before))
 assert.deepEqual([ref.images,ref.people,ref.tp,ref.fp,ref.bgFP,ref.smallWideTP],[617,1819,977,361,73,10])
 return Object.entries(training.rankers).map(([method,t])=>{
  const rank=read(folder,key+'-'+view+'-'+method+'.bin')
  assert.equal(digest(rank),t.sha256)
  const params=decode(rank)
  for(const im of images)im.ordered=order(im.obs,params)
  const tests=search(images,view),bytes=pack(body,rank,encode(tests.best.params))
  const model=unpack(bytes),c=parse(model.settings)
  const delta=images.map(({row,obs,ordered})=>compare(row,obs.base,gate(obs,c),select(ordered,c)))
  const metrics=report(delta)
  assert.equal(metrics.candidate.f1,tests.best.f1)
  assert.equal(metrics.gtIdentity.candidateVsRelease.lost,0)
  const record={key,view,method,sha256:digest(bytes),...tests}
  console.error(key,view,method,tests.best.tp,tests.best.fp,tests.best.f1.toFixed(5),JSON.stringify(c))
  return {bytes,record,metrics,training}
 })
}
function main(){
 const [manifest,folder,file,...keys]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const choices=keys.flatMap(key=>[0,1,2,3].flatMap(view=>evaluate(rows,folder,key,view)))
 choices.sort((a,b)=>byF1(a.record.best,b.record.best))
 const {bytes,record:selected,metrics,training}=choices[0]
 fs.writeFileSync(file,bytes,{flag:'wx'})
 console.log(JSON.stringify({selected,training,metrics,trials:choices.reduce((n,t)=>n+t.record.trials,0),
  choices:choices.map(t=>t.record)},null,2))
}
module.exports={grid,evaluate}
if(require.main===module)main()
