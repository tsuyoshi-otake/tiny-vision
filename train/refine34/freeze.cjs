// Pick one setting per inference budget. The short list is produced by
// search.cjs. Require gains in every calibration and development group.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {pack,unpack}=require('./codec.cjs')
const {make}=require('./search.cjs')
const {decide}=require('./detector.cjs')
const {measure,summarize}=require('./eval.cjs')
const {digest}=require('../wide26/trace.cjs')
const {stable}=require('../focus33/extract.cjs')
function shortlist(records){
 const list=[]
 for(const entry of records){
  for(const {aux,mode,recover} of entry.results){
   if(!recover)continue
   const {dev,cal}=recover
   const minimumGain=Math.min(...dev.folds,...cal.folds)
   if(minimumGain>0)list.push({aux,mode,minimumGain,...recover})
  }
 }
 return list.sort((a,b)=>b.minimumGain-a.minimumGain||b.utility-a.utility)
}
function main(){
 const [data,root,t,dest]=process.argv.slice(2)
 const results=path.join(dest,'results')
 const records=['plain','hybrid'].map(key=>JSON.parse(fs.readFileSync(path.join(results,key+'.json'))))
 const list=shortlist(records)
 const {photos}=make(data,root,t,'dev')
 const body=fs.readFileSync(path.join(t,'stable/body.bin'))
 assert.equal(digest(body),stable)
 const models=[]
 for(const aux of [0,1]){
  const entry=list.find(item=>item.aux===aux)
  assert(entry,'No qualifying setting')
  const {mode,c}=entry
  const rank=fs.readFileSync(path.join(t,'heads',mode+'-'+aux+'-5.bin'))
  const file=pack(body,rank,c),packed=unpack(file)
  const rows=photos.map(({row,g,views,probe})=>
   measure(row,decide(g,views,row.width,row.height,probe,packed.params,packed.c)))
  const metrics=summarize(rows)
  assert.equal(metrics.candidate.f1,entry.dev.f1)
  assert.equal(metrics.learned.tp,entry.dev.learnedTP)
  assert.equal(metrics.learned.fp,entry.dev.learnedFP)
  const name=aux?'refine':'single'
  const info={name,mode,c,sha256:digest(file),bytes:file.length,minimumGain:entry.minimumGain}
  models.push(info)
  fs.writeFileSync(path.join(dest,'vision-'+name+'.bin'),file,{flag:'wx'})
  fs.writeFileSync(path.join(results,name+'-dev.json'),JSON.stringify({...info,...metrics},null,2)+'\n')
 }
 console.log(JSON.stringify({trials:records.reduce((n,v)=>n+v.trials,0),list,models},null,2))
}
module.exports={shortlist}
if(require.main===module)main()
