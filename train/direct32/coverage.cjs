// Diagnostic only. Count distinct GTs reachable before score thresholding.
// Reads dev annotations, never used by inference or by the parameter search.
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {digest,api}=require('../wide26/trace.cjs')
const {score,summarize}=require('../wide26/eval.cjs')
const {hits}=require('../joint29/eval.cjs')
const {unpack}=require('./codec.cjs')
const {keys,features}=require('./features.cjs')
const {order,parse,decode,select,recover}=require('./detector.cjs')
function count(rows,root,bytes){
 const {body,rank,settings}=unpack(bytes),params=decode(rank),c=parse(settings)
 assert(c.mask===8&&c.blend===0&&rows.length===617)
 const hash=digest(body)
 const hashes=keys.map(k=>digest(fs.readFileSync(path.join(root,k,'body.bin'))))
 const coverage=Object.fromEntries(keys.map(k=>[k,{covered:0,newVsB:0,newVsAll:0,smallWide:0}]))
 const tally={missed:0,legacyB:0,directB:0,onlyDirectB:0,absentFromAllOld:0,
              eligible:0,aboveFloor:0,detectedByAddedBoxes:0}
 const models=rows.map(row=>{
  const g=JSON.parse(fs.readFileSync(path.join(root,'dev',row.id+'.bin')))
  assert.deepEqual(hashes,g.hashes)
  const i=g.hashes.indexOf(hash)
  assert(row.id===g.id&&i>=0&&i<keys.length)
  const side=g.side[i]
  const r=order(features(g,row.width,row.height,side),params)
  const lite=recover(r,c),before=select(r,{...c,floor:Infinity},lite),after=select(r,c,lite)
  const found=boxes=>hits(row,boxes,score(row,boxes))
  const baseHits=found(r.base),prevHits=found(before),newHits=found(after)
  const eligible=r.ranked.filter(t=>r.base.length>=c.minimum&&t.src===3&&
   t.overlap<c.overlap/100&&!before.some(b=>api.iou(t.b,b)>=.36))
  for(const [idx,person] of row.gt.entries()){
   if(!prevHits.has(idx)&&newHits.has(idx))tally.detectedByAddedBoxes++
   if(baseHits.has(idx))continue
   const covers=b=>api.iou(b,person)>=.5
   const old=g.legacy.some(covers),extra=side.some(covers)
   for(const [index,k] of keys.entries()){
    const counts=coverage[k]
    if(!g.side[index].some(covers))continue
    counts.covered++
    counts.newVsB+=+!old
    counts.newVsAll+=+(!old&&!g.original.some(covers)&&!g.a.some(covers))
    counts.smallWide+=+(person.h<75&&person.w/person.h>.37*Math.exp(1.35/2.25))
   }
   tally.missed++
   tally.legacyB+=+old
   tally.directB+=+extra
   tally.onlyDirectB+=+(extra&&!old)
   tally.absentFromAllOld+=+(extra&&!old&&!g.original.some(covers)&&!g.a.some(covers))
   tally.eligible+=+eligible.some(t=>covers(t.b))
   tally.aboveFloor+=+eligible.some(t=>t.p>=c.floor/100&&covers(t.b))
  }
  return {row,r,lite}
 })
 function sweep(minimum,floor){
  const counts=models.map(({row,r,lite})=>score(row,select(r,{...c,minimum,floor},lite)))
  const {tp,fp,bgFP,smallWideTP,f1}=summarize(counts)
  return {minimum,floor,tp,fp,bgFP,smallWideTP,f1}
 }
 const sensitivity=[c.minimum,0].flatMap(m=>[100,50,40,30,20,10,5,0].map(f=>sweep(m,f)))
 return {sha256:digest(bytes),images:rows.length,tally,coverage,selected:sweep(c.minimum,c.floor),sensitivity}
}
if(require.main===module){
 const [manifest,root,file]=process.argv.slice(2)
 console.log(JSON.stringify(count(JSON.parse(fs.readFileSync(manifest)),root,fs.readFileSync(file)),null,2))
}
