// Inference uses one adapted scan. The unmodified release used as the
// evaluation baseline does not run at inference time.
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {original,api,digest}=require('../wide26/trace.cjs')
const {candidates}=require('../power28/features.cjs')
const {select:recover}=require('../tail27/detector.cjs')
const {decode}=require('./codec.cjs')
const {createGrid}=require('./grid.cjs')

function settings(opts){
 const values=[opts.peers,opts.minimum,opts.protect/20,opts.aspect/5,opts.agreement/5,
  opts.support,opts.blend/10,opts.floor/5,opts.legacy/20,opts.limit/5]
 assert(values.every(x=>Number.isInteger(x)&&x>=0&&x<16),'Invalid decision code')
 return Buffer.from(Array.from({length:5},(_,i)=>values[2*i]*16+values[2*i+1]))
}
function pack(body,scorer,opts){
 assert.equal(body.length,124)
 assert.equal(scorer.length,opts.floor?60:0)
 assert.equal(body[90],0)
 assert.equal(body[120],0)
 // Horizontal bias is always zero by mirror symmetry in both heads.
 const bytes=Buffer.concat([original,Buffer.from('J29A'),body.subarray(0,90),body.subarray(91,120),
   body.subarray(121),scorer,settings(opts),Buffer.alloc(4)])
 bytes.writeUInt32LE(crc32(bytes.subarray(0,-4)),bytes.length-4)
 unpack(bytes)
 return bytes
}
function unpack(bytes){
 const b=Buffer.from(bytes)
 assert([4940,5000].includes(b.length),'Invalid model length')
 assert.equal(b.readUInt32LE(b.length-4),crc32(b.subarray(0,-4)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original)&&b.toString('latin1',4805,4809)==='J29A')
 const raw=b.subarray(4809,4931)
 const body=Buffer.concat([raw.subarray(0,90),Buffer.alloc(1),raw.subarray(90,119),Buffer.alloc(1),raw.subarray(119)])
 decode(body)
 const [peers,minimum,p,a,g,support,m,f,l,u]=Array.from(b.subarray(-9,-4)).flatMap(x=>[x>>4,x&15])
 assert(peers&&minimum&&u&&m<=10&&(f>0)===(b.length===5000),'Inconsistent settings')
 const c={body,hash:digest(body),peers,minimum,protect:p*20,aspect:a*5,
  agreement:g*5,support,blend:m*10,floor:f*5,legacy:l*20,limit:u*5}
 if(f){
  const r=b.subarray(4931,4991)
  c.coef=Array.from({length:52},(_,i)=>r.readInt8(i)*2**((r[52+Math.floor(i/13)]-128)/12))
  c.bias=r.readFloatLE(56)
  assert(Number.isFinite(c.bias))
 }
 return c
}
function evidence(b,group){
 let best=0,match=null,confidence=0
 for(const q of group){
  const overlap=api.iou(b,q)
  if(overlap>best){best=overlap;match=q}
  confidence=Math.max(confidence,overlap/(1+Math.exp(-q.score)))
 }
 return {best,match,confidence}
}
function prepare(grid,w,h,c){
 const base=grid.original.filter(a=>a.score>=.7)
 const old=grid.legacy.slice().sort((a,b)=>b.score-a.score)
 const support=base.map(b=>[b,evidence(b,old),evidence(b,grid.side)])
 const items=[]
 if(c.coef){
  for(const {b,source,x} of candidates(grid,w,h).rows){
   if(!source)continue
   let z=c.bias
   for(let i=0;i<x.length;i++)z+=x[i]*c.coef[i]
   items.push({b,p:1/(1+Math.exp(-z)),source})
  }
  items.sort((a,b)=>b.p-a.p)
 }
 return {base,old,support,items}
}
function select(data,c){
 const {base,support}=data
 // Keep suppression tied to unmodified primary boxes, even for a vetoed box.
 const added=recover(data,{...c,minimum:c.floor?c.minimum:Infinity,overlap:c.limit}).slice(base.length)
 const backed=t=>t.best>=c.agreement/100&&t.confidence>=c.support/100
 const out=[]
 for(const [b,old,side] of support){
  if(b.score<c.protect/100&&b.w/b.h>=c.aspect/100&&!backed(old)&&!backed(side))continue
  if(c.blend&&old.best>.30&&old.match.score>=-c.legacy/100){
   const q={...b}
   for(const k of ['x','y','w','h'])q[k]+=c.blend/100*(old.match[k]-b[k])
   out.push(q)
  }else out.push(b)
 }
 return out.concat(added)
}
function createDetector(bytes){
 const c=unpack(bytes),grid=createGrid(c.body)
 function compare(p,w,h){
  const data=prepare(grid.run(p,w,h),w,h,c)
  return {control:data.base,boxes:select(data,c)}
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={settings,pack,unpack,prepare,select,createDetector}
