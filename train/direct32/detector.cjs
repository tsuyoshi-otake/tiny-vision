// Use the extra B stream as evidence for primary boxes and for new candidates.
'use strict'
const assert=require('node:assert/strict')
const {api}=require('../wide26/trace.cjs')
const {features,DIM}=require('./features.cjs')
const {createGrid}=require('./grid.cjs')
const {unpack}=require('./codec.cjs')
const fields=[['floor',4,5],['minimum',2,1],['mask',4,1],['overlap',4,5],
 ['peers',2,1],['margin',3,25],['limit',3,5],['shield',4,20],['aspect',4,5],
 ['agreement',4,5],['support',2,5],['blend',4,10]]
function encode(c){
 let n=0,shift=0
 for(const [name,bits,step] of fields){
  const d=c[name]/step
  assert(Number.isInteger(d)&&d>=0&&d<2**bits,'Invalid '+name)
  n+=d*2**shift
  shift+=bits
 }
 assert(shift===40&&c.mask&&c.limit&&c.overlap&&c.overlap<=50&&c.blend<=100&&c.floor)
 const a=Buffer.alloc(5)
 a.writeUIntLE(n,0,5)
 return a
}
function parse(v){
 let n=v.readUIntLE(0,5)
 const c={}
 for(const [name,bits,step] of fields){
  c[name]=(n%2**bits)*step
  n=Math.floor(n/2**bits)
 }
 assert(encode(c).equals(v))
 return c
}
function decode(rank){
 assert.equal(rank.length,23)
 const coef=Array.from({length:DIM},(_,j)=>{
  const q=(rank[j>>1]>>(4*(j&1)))&15
  return (q>=8?q-16:q)*2**((rank[18+Math.floor(j/12)]-128)/12)
 })
 return {coef,bias:rank.readInt16LE(21)/256}
}
function order({base,items,legacy},{coef,bias}){
 const support=[],ranked=[]
 for(const {b,primary,src,overlap,old,side,x} of items){
  if(primary){support.push({b,old,side});continue}
  let z=bias
  for(let j=0;j<DIM;j++)z+=x[j]*coef[j]
  ranked.push({b,src,overlap,p:1/(1+Math.exp(-z))})
 }
 assert.equal(support.length,base.length)
 return {base,legacy,support,ranked:ranked.sort((a,b)=>b.p-a.p)}
}
function recover({base,legacy},c){
 const out=base.slice()
 if(!c.peers||base.length<c.peers)return out
 for(const b of legacy){
  if(b.score< -c.margin/100)break
  if(base.some(a=>api.iou(a,b)>=c.limit/100)||out.some(a=>api.iou(a,b)>=.36))continue
  const {x,y,w,h}=b
  out.push({x,y,w,h,score:-1/(1+Math.exp(b.score)),label:'person'})
 }
 return out
}
function select(data,c,lite=recover(data,c)){
 const {support,base,ranked}=data
 const out=[]
 const backed=t=>t.best>=c.agreement/100&&t.confidence>=c.support/100
 for(const {b,old,side} of support){
  if(b.score<c.shield/100&&b.w/b.h>=c.aspect/100&&!backed(old)&&!backed(side))continue
  if(c.blend&&side.best>.30&&side.match.score>=-1){
   const r={...b}
   for(const k of ['x','y','w','h'])r[k]+=c.blend/100*(side.match[k]-b[k])
   out.push(r)
  }else out.push(b)
 }
 for(let j=base.length;j<lite.length;j++)out.push(lite[j])
 if(base.length>=c.minimum)for(const {b,p,src,overlap} of ranked){
  if(p<c.floor/100)break
  if(!(c.mask&(1<<src))||overlap>=c.overlap/100||out.some(a=>api.iou(a,b)>=.36))continue
  const {x,y,w,h}=b
  out.push({x,y,w,h,score:p-2,label:'person'})
 }
 return out
}
function decide(g,w,h,rank,settings){
 const c=parse(settings),params=decode(rank)
 const prepare=s=>order(features(g,w,h,s),params)
 const data=prepare(g.side[0]),lite=recover(data,c)
 const boxes=select(data,c,lite),control=select(prepare(g.legacy),c,lite)
 return {base:data.base,control,boxes,lite}
}
function createDetector(bytes){
 const {body,rank,settings}=unpack(bytes),engine=createGrid([body])
 const params=decode(rank),c=parse(settings)
 function run(p,w,h){
  const g=engine.run(p,w,h)
  return select(order(features(g,w,h,g.side[0]),params),c)
 }
 return {run,compare:(p,w,h)=>decide(engine.run(p,w,h),w,h,rank,settings)}
}
module.exports={createDetector,decide,select,recover,order,decode,parse,encode}
