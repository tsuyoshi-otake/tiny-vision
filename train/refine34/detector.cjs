'use strict'
const {api}=require('../wide26/trace.cjs')
const {createGrid}=require('../direct32/grid.cjs')
const {recover}=require('../direct32/detector.cjs')
const {appendedScore}=require('../focus33/detector.cjs')
const {auxiliary}=require('../focus33/views.cjs')
const {features,DIM}=require('./features.cjs')
const {createProbe}=require('./probe.cjs')
const {unpack}=require('./codec.cjs')
function order(obs,{coef,bias},local=true){
 function rank({b,src,shared,values,backing}){
  let z=bias
  for(let j=0;j<DIM;j++)if(local||j<24||j>=30)z+=coef[j]*values[j]
  return {b,src,shared,backing,p:1/(1+Math.exp(-z))}
 }
 const legacy=obs.extra.filter(r=>r.src===1).map(r=>r.b)
 const trusted=recover({base:obs.base,legacy},{peers:3,margin:100,limit:10}).slice(obs.base.length)
 return {keep:obs.keep.map(rank),trusted,extra:obs.extra.map(rank).sort((a,b)=>b.p-a.p)}
}
function prior({keep},c){
 return keep.filter(({b,p,backing})=>p>=c.veto/100||(c.protect&&b.score>=c.protect/50)
   ||(c.hybrid&&(backing>=.60||b.w/b.h<.50))).map(r=>r.b)
}
function additions({keep,extra,trusted},c){
 // The trusted prefix preserves the old B ordering and its NMS. It has
 // priority over learned additions and is independent of their threshold.
 const chosen=c.hybrid?trusted.map(b=>({b,p:1,trusted:true})):[]
 if(keep.length<c.minimum)return chosen
 for(const item of extra){
  const {b,p,src,shared}=item
  if(p<c.floor/100)break
  if(c.scope===1&&!shared||c.scope===2&&src!==2)continue
  if(chosen.some(q=>api.iou(q.b,b)>=c.nms/100))continue
  chosen.push(item)
 }
 return chosen
}
function output({b,p}){
 const {x,y,w,h}=b
 return {x,y,w,h,score:appendedScore(p),label:'person'}
}
function select(r,c){
 return prior(r,c).concat(additions(r,c).map(output))
}
function decide(g,views,w,h,probe,params,c,compare=true){
 const obs=features(g,views,w,h,probe,c)
 const data=order(obs,params,!!c.local)
 const boxes=select(data,c)
 if(!compare)return boxes
 const control=order(features(g,views,w,h,probe,c,true),params,!!c.local)
 const kept=prior(data,c)
 return {base:obs.base,boxes,control:select(control,c),prior:kept,
   beforeLearned:boxes.slice(0,kept.length+(c.hybrid?data.trusted.length:0)),
   noProbe:c.local?select(order(obs,params,false),c):boxes,legacy:g.legacy,side:g.side[0]}
}
function createDetector(bytes){
 const {body,params,c}=unpack(bytes)
 const grid=createGrid([body]),more=auxiliary(c.aux?3:0)
 const create=c.local?createProbe():null
 function run(p,w,h,compare){
  const g=grid.run(p,w,h),views=more(p,w,h)
  const at=create?.(p,w,h),memo=new Map()
  function probe(b){
   if(!memo.has(b))memo.set(b,at(b))
   return memo.get(b)
  }
  return decide(g,views,w,h,probe,params,c,compare)
 }
 return {run:(p,w,h)=>run(p,w,h,false),compare:(p,w,h)=>run(p,w,h,true)}
}
module.exports={createDetector,decide,order,prior,additions,output,select,unpack}
