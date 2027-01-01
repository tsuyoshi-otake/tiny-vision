// Select the shared-layer checkpoint on primary predictions alone. The
// adapted grid's low-cutoff cache is filtered as in release photo mode.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {original,digest}=require('../wide26/trace.cjs')
const {score,summarize,paired}=require('../wide26/eval.cjs')
const {batch}=require('../wide26/batch.cjs')
const {load}=require('../tail27/features.cjs')
const {hits}=require('./eval.cjs')
function make(){
 const Release=require('../../release/tiny-vision-5k-v25.3.js')
 const net=new Release(original)
 return (row,p)=>JSON.stringify({id:row.id,original:net.run(p,row.width,row.height)})
}
function reference(dir,row){
 const r=JSON.parse(fs.readFileSync(path.join(dir,row.id+'.bin')))
 assert.equal(r.id,row.id)
 return r.original.filter(b=>b.score>=.7)
}
function main(){
 const [flag,manifest,cache,base,...keys]=process.argv.slice(2)
 assert.equal(flag,'--report')
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const refs=rows.map(row=>reference(base,row))
 const counts=refs.map((b,i)=>score(rows[i],b))
 const before=summarize(counts)
 assert.deepEqual([before.people,before.tp,before.fp,before.bgFP],[1819,977,361,73])
 const models=keys.map(key=>{
  const body=fs.readFileSync(path.join(cache,key+'.bin')),hash=digest(body)
  let kept=0
  const trial=rows.map((row,i)=>{
   const g=load(path.join(cache,'dev-'+key),row,hash)
   const boxes=g.original.filter(b=>b.score>=.7)
   const a=hits(row,refs[i],counts[i]),r=score(row,boxes),b=hits(row,boxes,r)
   for(const j of a)kept+=b.has(j)
   return r
  })
  const r=paired(counts,trial)
  const {tp,fp,f1,bgFP}=r.candidate
  return {strength:+key,hash,kept,new:tp-kept,lost:before.tp-kept,tp,fp,bgFP,f1,
    delta:r.deltaF1Points,ci:r.paired95Points}
 })
 // Require a preservation term. Use the no-distillation run as an ablation.
 const sorted=models.filter(t=>t.strength>0).sort((a,b)=>b.f1-a.f1||b.kept-a.kept)
 console.log(JSON.stringify({before,models,chosen:sorted[0].strength},null,2))
}
module.exports={reference}
if(require.main===module){
 if(process.argv[2]==='--report')main()
 else batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
}
