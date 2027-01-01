// Accuracy-oriented control. Reuse wide26's trained verifier and append
// exactly the same legacy B recoveries as the small one-pass control.
'use strict'
const assert=require('node:assert/strict'),fs=require('node:fs')
const {crc32}=require('node:zlib')
const {instrument,api,digest}=require('../wide26/trace.cjs')
const w26=require('../wide26/detector.cjs')
const {readHead,proposals}=require('../wide26/proposals.cjs')
const {more}=require('../wide26/views.cjs')
const {generate}=require('../wide26/features.cjs')
const indices=[4846,4851,4856,4861]
function seal(bytes){
 bytes.writeUInt32LE(crc32(bytes.subarray(0,-4)),4996)
 return bytes
}
function packMix(weights,params){
 const c=w26.unpack(weights)
 assert(c.consensus)
 const bytes=Buffer.from(weights)
 bytes.write('T27M',4805,'ascii')
 indices.forEach((pos,i)=>{
  assert(Number.isInteger(params[i])&&params[i]>=0&&params[i]<128)
  bytes[pos]|=params[i]<<1
 })
 return seal(bytes)
}
function readMix(src){
 const bytes=Buffer.from(src)
 assert(bytes.length===5000&&bytes.toString('latin1',4805,4809)==='T27M')
 assert.equal(bytes.readUInt32LE(4996),crc32(bytes.subarray(0,-4)),'Checksum mismatch')
 const [peers,margin,overlap,nms]=indices.map(pos=>bytes[pos]>>1)
 assert(peers>0&&overlap>0&&overlap<=100&&nms>0&&nms<=100)
 for(const pos of indices)bytes[pos]&=1
 bytes.write('W26B',4805,'ascii')
 return {c:w26.unpack(seal(bytes)),peers,margin,overlap,nms}
}
function add(control,base,legacy,cfg){
 const out=control.slice()
 if(base.length>=cfg.peers){
  for(const b of legacy.slice().sort((x,y)=>y.score-x.score)){
   if(b.score< -cfg.margin/100)break
   if(base.some(a=>api.iou(a,b)>=cfg.overlap/100)||out.some(a=>api.iou(a,b)>=cfg.nms/100))continue
   const {x,y,w,h}=b
   out.push({x,y,w,h,score:-1/(1+Math.exp(b.score)),label:'person'})
  }
 }
 return out
}
function createMix(bytes){
 const cfg=readMix(bytes),{c}=cfg,engine=instrument(bytes.subarray(0,4805))
 const heads=[readHead(c.head)]
 function compare(p,w,h){
  return api.reuse(p,()=>{
   const g=proposals(engine,p,w,h,heads,{...c,ratio:[c.ratio/100]})
   const base=g.original.filter(b=>b.score>=.7)
   // wide26's consensus requires an already kept primary neighbor. Neither
   // path can add a box to an empty image, so all four warps can be skipped.
   if(!base.length)return {base,boxes:[],control:[]}
   const views=more(engine.model,p,w,h,c.table)
   const rows=generate(engine.model,p,w,h,g,views,0,c.mask)
   const control=w26.select(w26.rank(rows,c),c)
   return {base,control,boxes:add(control,base,g.legacy,cfg)}
  })
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={packMix,readMix,add,createMix}
if(require.main===module){
 const [file,out]=process.argv.slice(2)
 const bytes=packMix(fs.readFileSync(file),[3,100,10,36])
 fs.writeFileSync(out,bytes)
 console.log(bytes.length,digest(bytes))
}
