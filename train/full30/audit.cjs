// Diagnostics on dev only. Compare candidate coverage against exactly
// the same release misses, irrespective of which detector eventually wins.
'use strict'
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs')
const {maximum,missed}=require('../tail27/ceiling.cjs')
const {api,digest}=require('../wide26/trace.cjs')
const {reference}=require('../joint29/primary.cjs')
const {score}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {parse,encode,prepare,select}=require('./detector.cjs')
const {unpack,pack}=require('./codec.cjs')

function audit(rows,root,key,bytes){
 const cfg=unpack(bytes),c=parse(cfg.settings)
 const totals={releaseMisses:0,withoutUpdates:0,withUpdates:0,bothBanks:0,
  individualNew:0,individualLost:0,matchedNewCandidates:0,matchedOnlyByUpdatedBank:0,
  smallWide:{people:0,before:0,after:0,new:0,lost:0,matched:0}}
 for(const row of rows){
  const get=dir=>JSON.parse(fs.readFileSync(path.join(root,dir,row.id+'.bin')))
  const a=get('frozen'),b=get('dev-'+key)
  assert(b.id===row.id&&a.id===row.id&&b.hash===cfg.hash&&a.mode==='frozen')
  const pool=g=>g.initial.concat(...g.peaks)
  const old=pool(a),now=pool(b)
  const ref=reference(path.join(root,'base'),row)
  const remaining=missed(row,ref),remainingSet=new Set(remaining)
  const boxes=select(prepare(b),c)
  const detected=hits(row,boxes,score(row,boxes))
  totals.releaseMisses+=remaining.length
  totals.withoutUpdates+=maximum(remaining,old)
  totals.withUpdates+=maximum(remaining,now)
  totals.bothBanks+=maximum(remaining,now.concat(old))
  row.gt.forEach((g,i)=>{
   const present=list=>list.some(p=>api.iou(p,g)>=.5)
   const before=present(old),after=present(now),found=detected.has(i)
   if(remainingSet.has(g)){
    totals.individualNew+=!before&&after
    totals.individualLost+=before&&!after
    totals.matchedNewCandidates+=found
    totals.matchedOnlyByUpdatedBank+=!before&&after&&found
   }
   if(g.h<75&&g.w/g.h>.37*Math.exp(.6)){
    const t=totals.smallWide
    t.people++;t.before+=before;t.after+=after
    t.new+=!before&&after;t.lost+=before&&!after;t.matched+=found
   }
  })
 }
 return {key,sha256:digest(bytes),...totals}
}
if(require.main===module){
 const [manifest,root]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const dev=JSON.parse(fs.readFileSync(path.join(root,'dev.json')))
 const results=dev.choices.map(({key,best,hash})=>{
  const body=fs.readFileSync(path.join(root,'fit-'+key,'body.bin'))
  assert.equal(digest(body),hash)
  return audit(rows,root,key,pack(body,encode(best.params)))
 })
 console.log(JSON.stringify(results,null,2))
}
module.exports={audit}
