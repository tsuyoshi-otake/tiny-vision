// Compare the joint and expanded-only ranker on the same dev proposals.
// The frozen detector is never changed. The floor sweep is diagnostic.
'use strict'
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {features,load}=require('./features.cjs')
const {pack,unpack}=require('./codec.cjs')
const {order,select,gate,decode,parse,encode}=require('./detector.cjs')
const read=file=>JSON.parse(fs.readFileSync(file))
function run(rows,root,previous,bytes,output){
 const dev=read(path.join(__dirname,'results/dev.json'))
 assert.equal(rows.length,617)
 assert.equal(digest(bytes),dev.selected.sha256)
 const {body,rank,settings}=unpack(bytes),c=parse(settings)
 const blob=fs.readFileSync(path.join(root,'expanded.bin'))
 const training=read(path.join(root,'expanded.json'))
 assert.equal(training.sha256,digest(blob))
 const specialized=pack(body,blob,encode({...c,mask:7}))
 if(output)fs.writeFileSync(output,specialized,{flag:'wx'})
 const old=decode(rank),fresh=decode(blob)
 const photos=rows.map(row=>{
  const {r,e}=load(row,root,dev.selected.key,'dev',digest(body),c.view)
  const zero=read(path.join(previous,'frozen',row.id+'.bin'))
  assert(zero.id===row.id&&zero.mode==='frozen')
  const pool=g=>g.initial.concat(...g.peaks)
  const before=pool(zero),after=pool(e)
  const known=hits(row,r.base,score(row,r.base)),targets=[]
  row.gt.forEach((g,i)=>{
   const covers=b=>api.iou(b,g)>=.5
   if(!known.has(i)&&!before.some(covers)&&after.some(covers))targets.push(i)
  })
  const obs=features(r,e,row.width,row.height)
  return {row,targets,control:gate(obs,c),joint:order(obs,old),specialist:order(obs,fresh)}
 })
 function sample(method,minimum,floor){
  let recovered=0
  const counts=photos.map(p=>{
   const pred=select(p[method],{...c,mask:7,minimum,floor},p.control)
   const s=score(p.row,pred)
   const found=hits(p.row,pred,s)
   recovered+=p.targets.filter(i=>found.has(i)).length
   return s
  })
  const {tp,fp,bgFP,smallWideTP,f1}=summarize(counts)
  return {minimum,floor,tp,fp,bgFP,smallWideTP,f1,recovered}
 }
 const newlyCovered=photos.reduce((a,p)=>a+p.targets.length,0)
 assert.equal(newlyCovered,71)
 const results={}
 for(const k of ['joint','specialist']){
  const curve=[c.minimum,0].flatMap(m=>[70,50,40,35,30,25,20,15,10,5,2,1,0].map(f=>sample(k,m,f)))
  results[k]={atFrozenSettings:sample(k,c.minimum,c.floor),curve}
 }
 return {model:digest(bytes),expandedModel:digest(specialized),training,newlyCovered,legacy:summarize(photos.map(p=>score(p.row,p.control))),results}
}
if(require.main===module){
 const [manifest,root,previous,file,output]=process.argv.slice(2)
 console.log(JSON.stringify(run(read(manifest),root,previous,fs.readFileSync(file),output),null,2))
}
