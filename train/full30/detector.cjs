// Select once from the shared body, A and B scan. All thresholds that
// vary in the search are packed in ten nibbles.
'use strict'
const assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {unpack}=require('./codec.cjs')
const {createStreams}=require('./streams.cjs')

const names=['cut','wide','shield','match','blend','peers','margin','overlap','bonus','vote']
function encode(c){
 const values=names.map(n=>c[n])
 assert(values.every(x=>Number.isInteger(x)&&x>=0&&x<16))
 return Buffer.from(Array.from({length:5},(_,i)=>values[2*i]*16+values[2*i+1]))
}
function parse(bytes){
 const v=Array.from(bytes).flatMap(x=>[x>>4,x&15])
 const c=Object.fromEntries(names.map((k,i)=>[k,v[i]]))
 assert(c.peers>0&&c.overlap>0&&c.blend<=10&&c.cut>0)
 return c
}
function nearest(b,arr){
 let overlap=0,peak=null
 for(const q of arr){
  const u=api.iou(q,b)
  if(u>overlap){overlap=u;peak=q}
 }
 return {overlap,peak}
}
function prepare({initial,peaks:[a,b]}){
 const main=initial.map(q=>({q,A:nearest(q,a),B:nearest(q,b)}))
 const extras=b.map(q=>({q,A:nearest(q,a)}))
 return {main,extras,group:initial.filter(q=>q.score>=.7).length>=2}
}
function select({main,extras,group},c){
 const boxes=[],base=[]
 // Codes 9+ tighten admission in sparse scenes only. The low threshold
 // for groups never changes which images qualify as groups.
 const cutoff=(c.cut>=9 && group) ? .6 : c.cut/10
 for(const {q,A,B} of main){
  if(q.score<cutoff)continue
  base.push(q)
  const backed=t=>t.overlap>=c.match/20&&t.peak&&t.peak.score>=-4
  if(q.score<c.shield/5&&q.w/q.h>=c.wide/20&&!backed(A)&&!backed(B))continue
  if(c.blend&&B.overlap>.30&&B.peak.score>=-1){
   const refined={...q}
   for(const k of ['x','y','w','h'])refined[k]+=(B.peak[k]-q[k])*c.blend/10
   boxes.push(refined)
  }else boxes.push(q)
 }
 if(base.length>=c.peers){
  const additions=[]
  for(const {q,A} of extras){
   const head=Math.max(0,Math.min(2,q.head-.8))
   const support=A.peak&&A.peak.score>=-2?A.overlap:0
   const score=q.score+c.bonus/10*head+c.vote/5*support
   if(score< -c.margin/5||base.some(b=>api.iou(q,b)>=c.overlap/20))continue
   additions.push({q,score})
  }
  for(const {q,score} of additions.sort((a,b)=>b.score-a.score)){
   if(boxes.some(b=>api.iou(b,q)>=.36))continue
   const {x,y,w,h}=q
   boxes.push({x,y,w,h,score:-1/(1+Math.exp(score)),label:'person'})
  }
 }
 return boxes
}
function createDetector(bytes,{frozen=false}={}){
 const {body,settings}=unpack(bytes),config=parse(settings)
 const engine=createStreams(body,frozen)
 function compare(p,w,h){
  const g=engine.run(p,w,h)
  return {control:g.initial.filter(b=>b.score>=.7),boxes:select(prepare(g),config)}
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={createDetector,encode,parse,prepare,select}
