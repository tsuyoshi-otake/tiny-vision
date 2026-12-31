// Dev-only diagnostic after freezing F30A. A person's coverage can be
// shared with other people. Only "matched" uses the one-to-one score order.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {api,digest}=require('../wide26/trace.cjs')
const {score}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {reference}=require('../joint29/primary.cjs')
const {prepare,select}=require('./detector.cjs')

function diagnose(rows,root,choice){
 const {key,hash,best}=choice
 const c=best.params
 assert.equal(hash,digest(fs.readFileSync(path.join(root,'fit-'+key,'body.bin'))))
 // Relax one gate at a time using the same scored candidates. These are
 // counterfactuals, never encoded or used for fixed-set selection.
 const conditions={selected:c,noPeerMinimum:{...c,peers:0},noBScoreFloor:{...c,margin:Infinity},
  noPrimaryOverlapGate:{...c,overlap:21},noWideVeto:{...c,shield:-Infinity},
  noPrimaryScoreFloor:{...c,cut:-Infinity}}
 const counts=Object.fromEntries(Object.keys(conditions).map(k=>[k,
   {tp:0,fp:0,newlyCoveredMatched:0,releaseMatchesLost:0}]))
 const patterns={}
 const lost={noCandidate:0,onlyA:0,otherUnselected:0,sharedFinalBox:0}
 let newlyCovered=0
 for(const row of rows){
  const read=folder=>JSON.parse(fs.readFileSync(path.join(root,folder,row.id+'.bin')))
  const before=read('frozen'),after=read('dev-'+key)
  assert(before.mode==='frozen'&&after.mode==='expanded'&&after.hash===hash)
  assert.equal(before.id,row.id)
  assert.equal(after.id,row.id)
  const ref=reference(path.join(root,'base'),row)
  const known=hits(row,ref,score(row,ref))
  const prepared=prepare(after),fresh=[]
  const original=before.initial.concat(...before.peaks)
  const sources=[after.initial,...after.peaks]
  const pattern=g=>sources.map((v,j)=>v.some(b=>api.iou(b,g)>=.5)?['P','A','B'][j]:'').join('')
  for(const [i,g] of row.gt.entries()){
   if(known.has(i)||original.some(b=>api.iou(b,g)>=.5))continue
   const k=pattern(g)
   if(!k)continue
   patterns[k]??={covered:0,matched:0}
   patterns[k].covered++
   newlyCovered++
   fresh.push([i,k])
  }
  for(const [name,params] of Object.entries(conditions)){
   const boxes=select(prepared,params),s=score(row,boxes),found=hits(row,boxes,s)
   const x=counts[name]
   x.tp+=s.tp;x.fp+=s.fp
   for(const [i,k] of fresh)if(found.has(i)){
    x.newlyCoveredMatched++
    if(name==='selected')patterns[k].matched++
   }
   for(const i of known)if(!found.has(i)){
    x.releaseMatchesLost++
    if(name!=='selected')continue
    const g=row.gt[i],k=pattern(g)
    if(boxes.some(b=>api.iou(b,g)>=.5))lost.sharedFinalBox++
    else if(!k)lost.noCandidate++
    else if(k==='A')lost.onlyA++
    else lost.otherUnselected++
   }
  }
 }
 assert.deepEqual([counts.selected.tp,counts.selected.fp],[best.tp,best.fp])
 assert.equal(counts.selected.releaseMatchesLost,choice.gtIdentity.candidateVsRelease.lost)
 return {key,newlyCovered,patterns,lost,counts}
}
if(require.main===module){
 const [manifest,root]=process.argv.slice(2)
 const rows=JSON.parse(fs.readFileSync(manifest))
 assert.equal(rows.length,617)
 const {choices}=JSON.parse(fs.readFileSync(path.join(root,'dev.json')))
 console.log(JSON.stringify(choices.map(c=>diagnose(rows,root,c)),null,2))
}
