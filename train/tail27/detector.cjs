// A single pass over v25.3. The direct path accepts verified side boxes
// without requiring a vote from the primary detector or a transformed image.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {api,original,digest}=require('../wide26/trace.cjs')
const {tap}=require('./tap.cjs')
const {decode,extract}=require('./grid.cjs')
const {features,DIM}=require('./features.cjs')
const SIZE=5000
const defaults={floor:30,overlap:30,minimum:0,maximum:0,peers:3,legacy:100,limit:10}
function pack(tail,rank,settings){
 const c={...defaults,...settings}
 const tag=c.verify?'T27B':'T27A'
 if(c.verify){
  assert(c.minimum===c.peers&&c.maximum===0&&c.limit===c.overlap)
  assert(c.peers<16&&Number.isInteger(c.support)&&c.support>=0&&c.support<16)
 }
 const codes=c.verify?[c.floor,c.limit,c.peers*16+c.support,c.legacy,c.protect,c.aspect,c.agreement]:
  [c.floor,c.overlap,c.minimum,c.maximum,c.peers,c.legacy,c.limit]
 assert.equal(tail.length,120)
 assert.equal(rank.length,60)
 assert(codes.every(v=>Number.isInteger(v)&&v>=0&&v<=255))
 const out=Buffer.concat([original,Buffer.from(tag),tail,rank,Buffer.from(codes),Buffer.alloc(4)])
 assert.equal(out.length,SIZE)
 out.writeUInt32LE(crc32(out.subarray(0,-4)),SIZE-4)
 unpack(out)
 return out
}
function compact(c=defaults){
 const codes=[c.peers,c.legacy,c.limit]
 assert(codes.every(v=>Number.isInteger(v)&&v>=0&&v<=255))
 const bytes=Buffer.concat([original,Buffer.from('T27L'),Buffer.from(codes),Buffer.alloc(4)])
 bytes.writeUInt32LE(crc32(bytes.subarray(0,-4)),bytes.length-4)
 unpack(bytes)
 return bytes
}
function unpack(src){
 const b=Buffer.from(src)
 const tag=b.toString('latin1',4805,4809)
 assert.equal(b.length,tag==='T27L'?4816:SIZE,'Invalid model length')
 assert.equal(b.readUInt32LE(b.length-4),crc32(b.subarray(0,-4)),'Checksum mismatch')
 assert(b.subarray(0,4805).equals(original)&&['T27A','T27B','T27L'].includes(tag))
 if(tag==='T27L'){
  const [peers,legacy,limit]=b.subarray(4809,4812)
  assert(limit>0&&limit<=100)
  return {peers,legacy,limit,minimum:Infinity,compact:true}
 }
 const tail=b.subarray(4809,4929)
 const coef=Array.from({length:DIM},(_,i)=>b.readInt8(4929+i)*2**((b[4981+Math.floor(i/13)]-128)/12))
 const bias=b.readFloatLE(4985)
 if(tag==='T27B'){
  const [floor,limit,joint,legacy,protect,aspect,agreement]=b.subarray(4989,4996)
  assert(floor>0&&floor<=100&&limit>0&&limit<=100&&agreement>0&&agreement<=100&&Number.isFinite(bias))
  return {head:decode(tail),hash:digest(tail),coef,bias,verify:true,floor,limit,overlap:limit,
          peers:joint>>4,minimum:joint>>4,maximum:0,legacy,protect,aspect,agreement,support:joint&15}
 }
 const [floor,overlap,minimum,maximum,peers,legacy,limit]=b.subarray(4989,4996)
 assert(Number.isFinite(bias)&&floor>0&&floor<=100&&overlap>0&&overlap<=100&&limit>0&&limit<=100)
 return {head:decode(tail),hash:digest(tail),coef,bias,floor,overlap,minimum,maximum,peers,legacy,limit}
}
function rank({original,legacy,side},c){
 const base=original.filter(b=>b.score>=.7)
 const items=side.map(b=>{
  const x=features(b,base,original,legacy)
  let z=c.bias
  for(let i=0;i<DIM;i++)z+=x[i]*c.coef[i]
  return {b,p:1/(1+Math.exp(-z))}
 }).sort((a,b)=>b.p-a.p)
 return {base,old:legacy.slice().sort((a,b)=>b.score-a.score),items}
}
function select({base,old,items},c){
 const out=c.verify?base.filter(b=>{
  if(b.score>=c.protect/100||b.w/b.h<c.aspect/100)return true
  const hit=q=>api.iou(q,b)>=c.agreement/100
  return old.some(hit)||items.some(t=>t.p>=c.support/100&&hit(t.b))
 }):base.slice()
 function add(b,score,overlap){
  if(base.some(a=>api.iou(a,b)>=Math.min(.36,overlap))||out.some(a=>api.iou(a,b)>=.36))return
  const {x,y,w,h}=b
  out.push({x,y,w,h,score,label:'person'})
 }
 if(base.length>=c.peers&&c.peers!==255){
  for(const b of old){
   if(b.score< -c.legacy/100)break
   add(b,-1/(1+Math.exp(b.score)),c.limit/100)
  }
 }
 if(base.length>=c.minimum){
  for(const {b,p} of items){
   if(p<c.floor/100)break
   if(c.maximum&&b.h>=c.maximum)continue
   add(b,p-2,c.overlap/100)
  }
 }
 return out
}
function createDetector(bytes){
 if(Buffer.from(bytes).toString("latin1",4805,4809)==="T27M")return require("./mix.cjs").createMix(bytes)
 const c=unpack(bytes),engine=tap()
 function compare(p,w,h){
  const g=extract(engine,p,w,h,c.compact?[]:[c.head],c)
  const r=rank({...g,side:g.side[0]||[]},c)
  const control=select(r,{...c,verify:false,minimum:Infinity})
  return {base:r.base,boxes:c.compact?control:select(r,c),control}
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={createDetector,pack,unpack,rank,select,defaults,compact}
if(require.main===module){
 const [tail,rank,config,out]=process.argv.slice(2)
 const bytes=pack(fs.readFileSync(tail),fs.readFileSync(rank),JSON.parse(fs.readFileSync(config)))
 fs.writeFileSync(out,bytes)
 console.log(bytes.length,digest(bytes))
}
