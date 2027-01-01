// Evaluate each setting only on the development manifest. The release cache
// is made by an independent unmodified detector (primary.cjs).
'use strict'
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs')
const {digest}=require('../wide26/trace.cjs')
const {score,summarize,sameBoxes}=require('../wide26/eval.cjs')
const {evaluate}=require('../tail27/eval.cjs')
const {load}=require('../tail27/features.cjs')
const {reference}=require('./primary.cjs')
const {identity,summary}=require('./eval.cjs')
const {pack,unpack,prepare,select}=require('./detector.cjs')
const defaults={peers:3,minimum:2,protect:160,aspect:50,agreement:60,support:0,
                blend:0,floor:0,legacy:100,limit:10}
function* options(learned){
 for(const floor of learned?[25,30,35,40,45,50,55,60]:[0])
 for(const minimum of floor?[1,2,3]:[2])
 for(const protect of [0,120,160,200])
 for(const agreement of protect?[50,60]:[60])
 for(const support of protect?[0,2]:[0])
 for(const blend of [0,50])
  yield {...defaults,floor,minimum,protect,agreement,support,blend}
}
function experiment(rows,folder,body,ranker){
 const learned=!!ranker.length
 const encode=params=>pack(body,ranker,params)
 const cfg=unpack(encode({...defaults,floor:learned?40:0}))
 const images=rows.map(row=>{
  const g=load(path.join(folder,'dev-'+row.strength),row,cfg.hash)
  const r=prepare(g,row.width,row.height,cfg)
  const base=reference(path.join(folder,'base'),row)
  return {row,base,r,control:score(row,r.base)}
 })
 const tested=[]
 for(const params of options(learned)){
  const totals=images.map(({row,r,control})=>{
   const pred=select(r,params)
   return sameBoxes(pred,r.base)?control:score(row,pred)
  })
  const {tp,fp,f1,bgFP,smallWideTP}=summarize(totals)
  tested.push({params,tp,fp,f1,bgFP,smallWideTP})
 }
 tested.sort((a,b)=>b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP)
 const best=tested.find(t=>t.bgFP<=73&&t.tp>=977)
 assert(best,'No option met the release background and TP requirements')
 const bytes=encode(best.params),model=unpack(bytes)
 const outcomes=images.map(({row,r,base})=>{
  const out={base,control:r.base,boxes:select(r,model)}
  const counts=evaluate(row,out)
  counts.changed=!sameBoxes(out.boxes,out.control)
  counts.kept=identity(row,out,counts)
  return counts
 })
 const report=summary(outcomes)
 const ablations={}
 for(const [name,overrides] of Object.entries({
   noVeto:{protect:0},noRefinement:{blend:0},noRecovery:{peers:Infinity,minimum:Infinity},
   noExtraRanker:{floor:0}})){
  const {tp,fp,f1,bgFP,smallWideTP}=summarize(images.map(({row,r})=>score(row,select(r,{...model,...overrides}))))
  ablations[name]={tp,fp,f1,bgFP,smallWideTP}
 }
 assert.equal(report.candidate.f1,best.f1)
 return {bytes,record:{sha256:digest(bytes),bytes:bytes.length,trials:tested.length,
          best,unrestricted:tested[0],ablations,...report}}
}
function main(){
 const [manifest,folder,file]=process.argv.slice(2)
 const read=f=>fs.readFileSync(path.join(folder,f))
 const strength=JSON.parse(read('primary.json')).chosen
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert(rows.length===617&&rows.reduce((n,r)=>n+r.gt.length,0)===1819)
 const tagged=rows.map(row=>({...row,strength}))
 const body=read(strength+'.bin')
 const trials=[Buffer.alloc(0),read('rank.bin')].map(buf=>experiment(tagged,folder,body,buf))
 trials.sort((a,b)=>b.record.best.f1-a.record.best.f1||a.bytes.length-b.bytes.length)
 fs.writeFileSync(file,trials[0].bytes,{flag:'wx'})
 console.log(JSON.stringify({strength,hash:digest(trials[0].bytes),
  choices:trials.map(t=>t.record)},null,2))
}
module.exports={experiment,defaults}
if(require.main===module)main()
