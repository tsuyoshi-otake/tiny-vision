// Choose on the dev split only. Retain raw primary predictions for comparison.
// Keep the native zero-update detector separate from the release reference.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest}=require('../wide26/trace.cjs')
const {score,summarize,sameBoxes}=require('../wide26/eval.cjs')
const {reference}=require('../joint29/primary.cjs')
const {compare,report}=require('./eval.cjs')
const {encode,parse,prepare,select}=require('./detector.cjs')
const {pack,unpack}=require('./codec.cjs')
function* grid(){
 for(const cut of [6,7,8,9,10,12])
 for(const [wide,shield,match] of [[10,0,12],[10,10,12],[10,8,10],[9,10,12],[8,8,10],[0,6,9]])
 for(const blend of [0,3,5])
 for(const peers of [2,3,5])
 for(const [margin,bonus,vote] of [[5,0,0],[3,0,0],[0,0,0],[1,2,5],[2,3,0],[0,3,6]])
 for(const overlap of [2,5])
  yield {cut,wide,shield,match,blend,peers,margin,bonus,vote,overlap}
}
function evaluate(data,boxes){
 const rows=data.map((d,i)=>compare(d.row,d.base,d.primary,boxes[i]))
 return report(rows)
}
function search(data){
 const trials=[]
 const cache=data.map(d=>({boxes:d.primary,counts:score(d.row,d.primary)}))
 function add(params){
  let tp=0,fp=0,bgFP=0,smallWideTP=0
  for(const [i,d] of data.entries()){
   const pred=select(d.prepared,params)
   if(!sameBoxes(pred,cache[i].boxes))cache[i]={boxes:pred,counts:score(d.row,pred)}
   const a=cache[i].counts
   tp+=a.tp;fp+=a.fp;bgFP+=a.bgFP;smallWideTP+=a.smallWideTP
  }
  trials.push({params,tp,fp,bgFP,smallWideTP,f1:2*tp/(1819+tp+fp)})
 }
 for(const params of grid())add(params)
 trials.sort((a,b)=>b.f1-a.f1||b.tp-a.tp||a.bgFP-b.bgFP)
 const best=trials.find(t=>t.bgFP<=73)??trials[0]
 return {count:trials.length,best,unrestricted:trials[0]}
}
function dataFor(rows,root,key){
 const pathAt=(folder,name)=>path.join(root,folder,name)
 const read=(folder,row)=>JSON.parse(fs.readFileSync(pathAt(folder,row.id+'.bin')))
 const noUpdate=key==='frozen'
 const body=fs.readFileSync(pathAt(noUpdate?'fit-16':'fit-'+key,noUpdate?'epoch-1.bin':'body.bin'))
 const hash=digest(body)
 const data=rows.map(row=>{
  const g=read(noUpdate?'frozen':'dev-'+key,row)
  assert.equal(g.hash,hash)
  assert.equal(g.id,row.id)
  assert.equal(g.mode,noUpdate?'frozen':'expanded')
  const base=reference(path.join(root,'base'),row)
  return {row,base,primary:g.initial.filter(b=>b.score>=.7),prepared:prepare(g)}
 })
 return {body,data}
}
function main(){
 const [manifest,root,output,...keys]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 assert.equal(rows.reduce((a,r)=>a+r.gt.length,0),1819)
 const choices=keys.map(key=>{
  const {body,data}=dataFor(rows,root,key)
  const raw=summarize(data.map(d=>score(d.row,d.primary)))
  const trial=search(data),params=trial.best.params
  const bytes=pack(body,encode(params))
  const parsed=parse(unpack(bytes).settings)
  const boxes=data.map(d=>select(d.prepared,parsed))
  const metrics=evaluate(data,boxes)
  assert.equal(metrics.candidate.f1,trial.best.f1)
  assert.equal(metrics.control.f1,raw.f1)
  assert.deepEqual([metrics.baseline.tp,metrics.baseline.fp,metrics.baseline.bgFP],[977,361,73])
  console.error(key,raw.tp,raw.fp,raw.bgFP,raw.f1,trial.best)
  return {bytes,boxes,record:{key,hash:digest(body),...trial,...metrics}}
 })
 choices.sort((a,b)=>(a.record.candidate.bgFP>73)-(b.record.candidate.bgFP>73)||
   b.record.candidate.f1-a.record.candidate.f1||b.record.candidate.tp-a.record.candidate.tp)
 const {bytes,record,boxes}=choices[0]
 const {data}=dataFor(rows,root,'frozen')
 const ablation=report(data.map((d,i)=>compare(d.row,d.base,select(d.prepared,record.best.params),boxes[i])))
 const nativeZero=summarize(data.map(d=>score(d.row,d.primary)))
 fs.writeFileSync(output,bytes,{flag:'wx'})
 console.log(JSON.stringify({sha256:digest(bytes),selected:record.key,nativeZero,
   choices:choices.map(t=>t.record),ablation},null,2))
}
module.exports={dataFor,search,grid}
if(require.main===module)main()
