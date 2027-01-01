// Preserve all existing boxes and their order, append new detections only.
'use strict'
const assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {createStreams}=require('../full30/streams.cjs')
const {features,reference,DIM}=require('./features.cjs')
const {unpack}=require('./codec.cjs')
// Values that are not varied in this experiment still travel with the file.
const masks=[7,31,39,63]
const fields=[['view',2,1],['minimum',2,1],['mask',2,1],['overlap',4,5],
 ['nms',4,4],['floor',7,1],['peers',2,1],['margin',3,25],['limit',3,5],['suppress',3,6]]
function encode(c){
 let n=0,offset=0
 for(const [name,bits,step] of fields){
  const value=name==='mask'?masks.indexOf(c.mask):c[name]/step
  assert(Number.isInteger(value)&&value>=0&&value<(1<<bits),'Invalid '+name)
  n+=value*2**offset
  offset+=bits
 }
 assert(c.overlap&&c.overlap<=50&&c.nms&&c.floor&&c.floor<=100&&c.limit&&c.suppress)
 const v=Buffer.alloc(4)
 v.writeUInt32LE(n)
 return v
}
function parse(v){
 const c={}
 let n=v.readUInt32LE()
 for(const [name,bits,step] of fields){
  const digit=n&((1<<bits)-1)
  c[name]=name==='mask'?masks[digit]:digit*step
  n>>>=bits
 }
 assert(encode(c).equals(v))
 return c
}
function decode(rank){
 assert.equal(rank.length,32)
 const coef=Array.from({length:DIM},(_,j)=>{
  const q=(rank[j>>1]>>(4*(j&1)))&15
  return (q>=8?q-16:q)*2**((rank[27+Math.floor(j/18)]-128)/12)
 })
 return {coef,bias:rank.readInt16LE(30)/256}
}
function order({base,items,legacy},{coef,bias}){
 const ranked=items.map(({b,src,overlap,x})=>{
  let z=bias
  for(let j=0;j<DIM;j++)z+=coef[j]*x[j]
  return {b,src,overlap,prob:1/(1+Math.exp(-z))}
 }).sort((a,b)=>b.prob-a.prob)
 return {base,ranked,legacy}
}
// Keep the optional legacy B additions ahead of the learned recoveries.
function gate({base,legacy},c){
 const out=base.slice()
 if(!c.peers||base.length<c.peers)return out
 for(const b of legacy.slice().sort((a,b)=>b.score-a.score)){
  if(b.score< -c.margin/100)break
  if(base.some(a=>api.iou(a,b)>=c.limit/100)||out.some(a=>api.iou(a,b)>=c.suppress/100))continue
  const {x,y,w,h}=b
  out.push({x,y,w,h,score:-1/(1+Math.exp(b.score)),label:'person'})
 }
 return out
}
function select({base,ranked,legacy},c,old){
 const out=old?old.slice():gate({base,legacy},c)
 if(base.length<c.minimum)return out
 for(const {b,src,overlap,prob} of ranked){
  if(prob<c.floor/100)break
  if(!(c.mask&(1<<src))||overlap>=c.overlap/100)continue
  if(out.some(a=>api.iou(a,b)>=c.nms/100))continue
  const {x,y,w,h}=b
  // All release detections have score >= .7. Never displace their GTs.
  out.push({x,y,w,h,score:prob-2,label:'person'})
 }
 return out
}
function createDetector(bytes,{frozen=false}={}){
 const {body,rank,settings}=unpack(bytes)
 const c=parse(settings),params=decode(rank),original=reference()
 const engine=createStreams(body,frozen)
 function infer(p,w,h,share){
  const shared=share??original(p,w,h,c.view,c.minimum)
  const {base}=shared
  const control=gate(shared,c)
  if(base.length<c.minimum)return {base,shared,boxes:control.slice(),control}
  const obs=features(shared,engine.run(p,w,h),w,h)
  const boxes=select(order(obs,params),c,control)
  return {base,shared,boxes,control}
 }
 return {compare:(p,w,h,shared)=>infer(p,w,h,shared),run:(p,w,h)=>infer(p,w,h).boxes}
}
module.exports={createDetector,encode,parse,decode,order,select,gate}
