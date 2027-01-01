// P28A = 4805 release bytes + tag(4) + ASCII branch(123) + scorer(60)
// + decision settings(4) + little-endian CRC32(4).
'use strict'
const assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {api,original,digest}=require('../wide26/trace.cjs')
const {tap}=require('../tail27/tap.cjs')
const {extract}=require('../tail27/grid.cjs')
const {decode}=require('./power.cjs')
const {project}=require('./project.cjs')
const {candidates}=require('./features.cjs')
function pack(head,ranker,params){
 const a=[params.minimum,params.mask,params.add,params.overlap]
 assert(a.every(n=>Number.isInteger(n)&&n>=0&&n<=255))
 assert.equal(head.length,123)
 assert.equal(ranker.length,60)
 const out=Buffer.concat([original,Buffer.from('P28A'),head,ranker,Buffer.from(a),Buffer.alloc(4)])
 out.writeUInt32LE(crc32(out.subarray(0,-4)),4996)
 unpack(out)
 return out
}
function unpack(bytes){
 const b=Buffer.from(bytes)
 assert.equal(b.length,5000,'Expected 5000 bytes')
 assert.equal(b.readUInt32LE(4996),crc32(b.subarray(0,-4)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original)&&b.toString('latin1',4805,4809)==='P28A')
 const body=b.subarray(4809,4932)
 const coef=Array.from({length:52},(_,i)=>b.readInt8(4932+i)*2**((b[4984+Math.floor(i/13)]-128)/12))
 const bias=b.readFloatLE(4988)
 const [minimum,mask,add,overlap]=b.subarray(4992,4996)
 assert(Number.isFinite(bias)&&minimum<=10&&mask>=1&&mask<=7&&add>0&&add<=100&&overlap>0&&overlap<=100)
 return {hash:digest(body),head:decode(body),coef,bias,minimum,mask,add,overlap}
}
function rank(grid,w,h,c){
 const {base,rows}=candidates(grid,w,h)
 const extra=[]
 for(const {b,source,x} of rows){
  if(source===0&&b.score>=.7)continue
  let z=c.bias
  for(let i=0;i<52;i++)z+=x[i]*c.coef[i]
  const p=1/(1+Math.exp(-z))
  extra.push({b,source,p})
 }
 extra.sort((a,b)=>b.p-a.p)
 return {base,extra}
}
function select({base,extra},c){
 const out=base.slice()
 if(base.length<c.minimum)return out
 for(const {b,p,source} of extra){
  if(p<c.add/100)break
  if(!(c.mask & (1<<source)))continue
  if(base.some(a=>api.iou(a,b)>=c.overlap/100)||out.some(a=>api.iou(a,b)>=.36))continue
  const {x,y,w,h}=b
  // Primary detections are matched first; the supplements retain rank order.
  out.push({x,y,w,h,score:p-1,label:'person'})
 }
 return out
}
function createDetector(bytes){
 if(Buffer.from(bytes).toString('latin1',4805,4809)==='P28S')return require('./sparse.cjs').createSparse(bytes)
 const c=unpack(bytes),engine=tap()
 function predict(p,w,h,control){
  const g=extract(engine,p,w,h,[c.head],null,project)
  const grid={original:g.original,legacy:g.legacy,side:g.side[0]}
  const r=rank(grid,w,h,c)
  const ans={base:r.base,boxes:select(r,c)}
  if(control)ans.control=select(rank({...grid,side:[]},w,h,c),c)
  return ans
 }
 return {run:(p,w,h)=>predict(p,w,h,false).boxes,compare:(p,w,h)=>predict(p,w,h,true)}
}
module.exports={pack,unpack,rank,select,createDetector}
