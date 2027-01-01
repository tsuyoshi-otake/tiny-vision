'use strict'
const {api}=require('../wide26/trace.cjs')
const {createGrid}=require('../direct32/grid.cjs')
const {recover}=require('../direct32/detector.cjs')
const {features,DIM}=require('./features.cjs')
const {auxiliary}=require('./views.cjs')
const {unpack}=require('./codec.cjs')

function order(obs,{coef,bias},c){
 const {base,support}=obs,lite=recover(obs,c)
 const ranked=obs.items.map(({b,x,overlap})=>{
  let z=bias
  for(let j=0;j<DIM;j++)z+=x[j]*coef[j]
  return {b,overlap,p:1/(1+Math.exp(-z))}
 }).sort((a,b)=>b.p-a.p)
 return {base,lite,support,ranked}
}
function prepare(g,w,h,views,params,c,side=g.side[0]){
 return order(features(g,w,h,views,c.view,side),params,c)
}
function verify(b,c){
 // The same four bits store aspect in steps of .05 or height in steps of 10px.
 return b.score<c.protect/100&&(c.vote?b.h>=c.aspect*2:b.w/b.h>=c.aspect/100)
}
function primary({base,lite,support},c){
 if(!c.protect)return lite.slice()
 const out=[]
 for(const [b,old,side,a,small,warped] of support){
  if(verify(b,c)){
   // The two B branches are strongly correlated. Together they get one vote.
   const match=Math.max(old,side),threshold=c.agreement/100
   if(c.vote){
    if([match,a,small,warped].filter(v=>v>=threshold).length<2)continue
   }else if(match<threshold)continue
  }
  out.push(b)
 }
 for(let j=base.length;j<lite.length;j++)out.push(lite[j])
 return out
}
// A saturated sigmoid can round to exactly 1. Keep every addition strictly
// below -1 even then, while testing the cutoff against the original p.
const appendedScore=p=>Math.min(p-2,-1-Number.EPSILON)
function select(data,c){
 const out=primary(data,c)
 if(data.base.length>=c.minimum)for(const {b,p,overlap} of data.ranked){
  if(p<c.floor/100)break
  if(overlap>=c.overlap/100||out.some(a=>api.iou(a,b)>=c.nms/100))continue
  const {x,y,w,h}=b
  out.push({x,y,w,h,score:appendedScore(p),label:'person'})
 }
 return out
}
function decide(g,w,h,views,params,c){
 const data=prepare(g,w,h,views,params,c)
 const boxes=select(data,c)
 const control=select(prepare(g,w,h,views,params,c,g.legacy),c)
 const noViews=c.view?select(prepare(g,w,h,[[],[]],params,c),c):boxes
 return {base:data.base,lite:data.lite,boxes,control,noViews}
}
function createDetector(bytes){
 const {body,params,c}=unpack(bytes)
 const grid=createGrid([body]),extra=auxiliary(c.view)
 function infer(p,w,h,compare){
  const g=grid.run(p,w,h)
  const base=g.original.filter(b=>b.score>=.7)
  const need=base.length>=c.minimum||(c.vote&&base.some(b=>verify(b,c)))
  const views=need?extra(p,w,h):[[],[]]
  if(compare)return decide(g,w,h,views,params,c)
  return select(prepare(g,w,h,views,params,c),c)
 }
 return {run:(p,w,h)=>infer(p,w,h,false),compare:(p,w,h)=>infer(p,w,h,true)}
}
module.exports={createDetector,decide,prepare,primary,order,select,unpack,appendedScore}
