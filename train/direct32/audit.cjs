// Three native scans share B. For the second, only the new 3x3 and 3x1
// kernels are zeroed. For the third, the entire new readout is zeroed.
'use strict'
const {unpack}=require('./codec.cjs')
const {createGrid}=require('./grid.cjs')
const {features}=require('./features.cjs')
const {parse,decode,decide,order,select}=require('./detector.cjs')
const {score,paired,sameBoxes}=require('../wide26/eval.cjs')
const {report}=require('../full30/eval.cjs')
function createAudit(bytes){
 const {body,rank,settings}=unpack(bytes),params=decode(rank),c=parse(settings)
 // 64**11 is already zero in the low 64 bits, as are higher powers.
 const noKernels=Buffer.from(body).fill(64,0,159)
 const noHead=Buffer.from(body).fill(0,170,180).fill(0,185)
 const grid=createGrid([body,noKernels,noHead])
 return (p,w,h)=>{
  const g=grid.run(p,w,h)
  const out=decide(g,w,h,rank,settings)
  function test(i){
   return select(order(features(g,w,h,g.side[i]),params),c,out.lite)
  }
  // Recovered legacy boxes score above -1 and the ranker appends below -1.
  const noRanker=out.boxes.filter(b=>b.score>=-1)
  return {...out,noKernels:test(1),noHead:test(2),noRanker}
 }
}
function audit(row,out){
 const r={nativeMatchesOriginal:sameBoxes(out.control,out.noHead),
          rankerAdditions:out.boxes.length-out.noRanker.length}
 for(const k of ['noKernels','noHead','noRanker']){
  r[k]=score(row,out[k])
  r[k+'Changed']=!sameBoxes(out.boxes,out[k])
 }
 return r
}
function summarize(rows){
 const out=report(rows)
 out.ablations={nativeMatchesOriginal:rows.filter(r=>r.audit.nativeMatchesOriginal).length,
                rankerAdditions:rows.reduce((n,r)=>n+r.audit.rankerAdditions,0)}
 for(const k of ['noKernels','noHead','noRanker']){
  const {baseline,deltaF1Points,paired95Points}=paired(rows.map(r=>r.audit[k]),rows.map(r=>r.trial))
  out.ablations[k]={baseline,deltaF1Points,paired95Points,
                     changedImages:rows.filter(r=>r.audit[k+'Changed']).length}
 }
 return out
}
module.exports={createAudit,audit,summarize}
