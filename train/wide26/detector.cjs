// Experimental synchronous photo detector, separate from the stable release.
// The entire 195-byte extension (including transforms and decisions) is packed.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {crc32}=require('node:zlib')
const {instrument,original,api,digest}=require('./trace.cjs')
const {readHead,proposals}=require('./proposals.cjs')
const {more,defaults}=require('./views.cjs')
const {generate,DIM}=require('./features.cjs')
const {consensus}=require('./consensus.cjs')
const SIZE=5000
function pack(head,rank,options={}){
 const {ratio=74,limit=60,cap=20,table=defaults,threshold=35,nms=40,vote=55,
        blend=50,protect=255,boost=100,mask=127}=options
 assert(head.length===30&&rank.length===127&&table.length===20)
 const decision=options.consensus?[threshold,nms,vote,options.minimum,protect,options.align,mask]:
  [threshold,nms,vote,blend,protect,boost,mask]
 const settings=[ratio,limit,cap,...table,...decision]
 assert(settings.every(v=>Number.isInteger(v)&&v>=0&&v<=255))
 const bytes=Buffer.concat([original,Buffer.from(options.consensus?'W26B':'W26A'),head,Buffer.from(settings),rank,Buffer.alloc(4)])
 assert.equal(bytes.length,SIZE)
 bytes.writeUInt32LE(crc32(bytes.subarray(0,-4)),SIZE-4)
 unpack(bytes)
 return bytes
}
function unpack(src){
 const b=Buffer.from(src)
 assert.equal(b.length,SIZE,'Expected a packed 5000-byte research model')
 assert.equal(crc32(b.subarray(0,-4)),b.readUInt32LE(SIZE-4),'Invalid model checksum')
 const mode=b.toString('latin1',4805,4809)
 assert(b.subarray(0,4805).equals(original)&&['W26A','W26B'].includes(mode),'Incompatible release')
 const head=b.subarray(4809,4839)
 const [ratio,limit,cap]=b.subarray(4839,4842)
 const table=Array.from(b.subarray(4842,4862))
 const [threshold,nms,vote,blend,protect,boost,mask]=b.subarray(4862,4869)
 assert([37,74].includes(ratio)&&limit>0&&limit<=60&&cap>0&&cap<=64)
 for(let i=0;i<20;i+=5)assert(table[i]&&table[i+1]&&table[i+2]<=50&&table[i+3]>=24&&table[i+3]<=64&&table[i+4]<=1)
 assert(threshold>0&&threshold<100&&nms>0&&nms<=100&&vote>0&&vote<=100&&(mode==='W26B'?blend>0&&boost>0&&boost<=100:blend<=100)&&mask<128&&mask&1)
 const weights=Array.from({length:DIM},(_,j)=>b.readInt8(4869+j)*2**((b[4984+Math.floor(j/15)]-128)/12))
 const bias=b.readFloatLE(4992)
 assert(Number.isFinite(bias))
 const params=mode==='W26B'?{consensus:true,minimum:blend,align:boost}:{blend,boost}
 return {head,ratio,limit,cap,table,threshold,nms,vote,protect,mask,weights,bias,...params}
}
function rank(rows,c){
 return rows.map(({b,source,x})=>{
  let z=c.bias
  for(let i=0;i<DIM;i++)z+=c.weights[i]*x[i]
  return {b,source,z}
 })
}
function select(ranked,c){
 if(c.consensus)return consensus(ranked,c)
 const candidates=[],voters=[]
 for(const {b,source,z} of ranked){
  const normal=source===0&&b.score>=.7
  const p=1/(1+Math.exp(-z-(normal?(c.boost-100)/50:0)))
  const locked=normal&&c.protect!==255&&b.score>=c.protect/50
  // Keep protected boxes in their release order. A weak alternate may vote
  // on localization even if it cannot introduce a new detection.
  if(c.blend)voters.push({...b,score:p})
  if(locked||p>=c.threshold/100)candidates.push({...b,score:locked?1+b.score:p,locked})
 }
 candidates.sort((a,b)=>b.score-a.score)
 const kept=[]
 for(const b of candidates){
  if(!b.locked&&kept.some(a=>api.iou(a,b)>=c.nms/100))continue
  let x=b.x,y=b.y,w=b.w,h=b.h
  if(c.blend){
   let tx=0,ty=0,tw=0,th=0,t=0
   for(const a of voters){
    const u=api.iou(a,b)
    if(u<c.vote/100)continue
    const v=Math.min(a.score,1)*u
    tx+=a.x*v;ty+=a.y*v;tw+=a.w*v;th+=a.h*v;t+=v
   }
   const mix=c.blend/100
   if(t>0){
    x+=(tx/t-x)*mix;y+=(ty/t-y)*mix;w+=(tw/t-w)*mix;h+=(th/t-h)*mix
   }
  }
  kept.push({x,y,w,h,score:b.score,label:'person'})
 }
 return kept
}
function createDetector(bytes,options={}){
 const c=unpack(bytes),engine=instrument(bytes.subarray(0,4805),options)
 const heads=[readHead(c.head)]
 function infer(p,w,h){
  const g=proposals(engine,p,w,h,heads,{...c,ratio:[c.ratio/100]})
  const base=g.original.filter(b=>b.score>=.7)
  const views=more(engine.model,p,w,h,c.table)
  const rows=generate(engine.model,p,w,h,g,views,0,c.mask)
  return {base,boxes:select(rank(rows,c),c)}
 }
 function compare(p,w,h){
  return options.share===false?infer(p,w,h):api.reuse(p,()=>infer(p,w,h))
 }
 return {compare,run:(p,w,h)=>compare(p,w,h).boxes}
}
module.exports={createDetector,pack,unpack,rank,select}
if(require.main===module){
 const [head,ranker,config,out]=process.argv.slice(2)
 const data=pack(fs.readFileSync(head),fs.readFileSync(ranker),JSON.parse(fs.readFileSync(config)))
 fs.writeFileSync(out,data)
 console.log(data.length,digest(data))
}
