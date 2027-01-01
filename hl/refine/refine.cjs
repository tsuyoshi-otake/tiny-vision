// Freeze the original local proposal scores. Do not apply the old final cut
// until the independent image verifier has seen the plausible low scores too.
'use strict'
const {spawn}=require('node:child_process'),path=require('node:path')
const m=require('./local.json')
function iou(a,b){
 const w=Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x)
 if(w<=0)return 0
 const h=Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y)
 return h<=0?0:w*h/(a.w*a.h+b.w*b.h-w*h)
}
function rank(x){
 let z=m.coeff[x.length]
 for(let i=0;i<x.length;i++)z+=x[i]*m.coeff[i]
 z+=m.base
 for(const tree of m.trees){
  let n=tree[0]
  while(n.length>1)n=tree[x[n[0]]<=n[1]?n[2]:n[3]]
  z+=n[0]
 }
 return z*.5
}
function proposals(rows,W,H){
 const all=[]
 for(const row of rows){
  const {box,feats,peers}=row
  const x=feats.map(t=>+t.toFixed(6)),score=rank(x)
  if(score< -4.2)continue
  const near=peers.filter(Boolean)
  const [a,b,w,h]=box.map((v,j)=>v+(near.reduce((s,q)=>s+q[j],0)/near.length-v)*m.blend)
  const l=a-w*m.expand,t=b-h*.018
  const r=Math.min(W,l+w*(1+2*m.expand)),end=Math.min(H,t+h*1.036)
  const left=Math.max(0,l),top=Math.max(0,t)
  if(r>left&&end>top)all.push({x:left,y:top,w:r-left,h:end-top,score,source:row,features:x})
 }
 all.sort((a,b)=>b.score-a.score)
 const keep=[]
 for(const b of all){
  if(keep.some(a=>iou(a,b)>=.54))continue
  keep.push(b)
  if(keep.length===24)break
 }
 return keep
}

// One persistent process, one in-flight request. Transport is included in timings.
function verifier(){
 const proc=spawn(path.join(__dirname,'verify-boxes'),[],{stdio:['pipe','pipe','inherit']})
 let error
 proc.on('error',e=>{error=e})
 proc.stdin.on('error',e=>{error=e;proc.kill()})
 const stream=proc.stdout[Symbol.asyncIterator]()
 const done=new Promise(r=>proc.on('close',r))
 async function apply(p,w,h,boxes){
  if(!boxes.length)return
  const packet=Buffer.alloc(12+boxes.length*16)
  packet.writeUInt32LE(w);packet.writeUInt32LE(h,4);packet.writeUInt32LE(boxes.length,8)
  for(const [i,b] of boxes.entries()){
   packet.writeFloatLE(b.x,12+i*16);packet.writeFloatLE(b.y,16+i*16)
   packet.writeFloatLE(b.w,20+i*16);packet.writeFloatLE(b.h,24+i*16)
  }
  proc.stdin.write(packet);proc.stdin.write(p)
  let data=Buffer.alloc(0)
  while(data.length<24*boxes.length){
   const r=await stream.next()
   if(r.done)throw error||Error('Incomplete CNN verification')
   data=data.length?Buffer.concat([data,r.value]):r.value
  }
  if(data.length!==24*boxes.length)throw Error('Invalid verifier response')
  for(const [i,b] of boxes.entries()){
   b.extra=Array.from({length:6},(_,j)=>data.readFloatLE(i*24+4*j))
   if(!b.extra.every(Number.isFinite))throw Error('Invalid CNN output')
  }
 }
 async function close(){
  proc.stdin.end()
  const status=await done
  if(error||status!==0)throw error||Error('Verifier exit '+status)
 }
 return {apply,close}
}
function finish(boxes,c,W,H){
 const hits=[]
 for(const b of boxes){
  const u=b.extra
  const cnn=Math.max(-4,Math.min(4,u[0]))+.8*(u[1]-1.5)
  const z=b.score+c.mix*(b.enhanced-b.score)+c.gain*cnn
  if(z<c.cut)continue
  const delta=j=>Math.max(-.2,Math.min(.2,u[j+2]/4))*c.loc
  const x=Math.max(0,b.x+b.w*delta(0)),y=Math.max(0,b.y+b.h*delta(1))
  const w=Math.min(W-x,b.w*(1+delta(2))),h=Math.min(H-y,b.h*(1+delta(3)))
  if(w>0&&h>0)hits.push({x,y,w,h,score:z,label:'person'})
 }
 hits.sort((a,b)=>b.score-a.score)
 const output=[]
 for(const b of hits)if(!output.some(q=>iou(b,q)>=c.nms))output.push(b)
 return output
}
function createRefined({collect=false}={}){
 const {createHybrid}=require('./local.cjs')
 const c=collect?null:require('./calibration.json')
 const local=createHybrid({mode:'local',collect:true}),secondary=verifier()
 let stats={},busy=false,closed=false
 async function run(p,w,h){
  if(closed||busy)throw Error('Run one frame at a time on an open detector')
  busy=true
  try{
   const selected=await local.run(p,w,h,proposals)
   // Below this development-set gate no candidate survived the final cut.
   const boxes=collect?selected:selected.filter(b=>b.enhanced>=-2.6)
   if(selected.some(b=>!Number.isFinite(b.enhanced)))throw Error('Missing local features')
   const t=process.hrtime.bigint()
   await secondary.apply(p,w,h,boxes)
   stats={...local.lastStats,verified:boxes.length,verifierNs:Number(process.hrtime.bigint()-t)}
   return collect?boxes:finish(boxes,c,w,h)
  }finally{busy=false}
 }
 async function close(){
  if(busy)throw Error('Finish active frame before closing')
  if(!closed){closed=true;await Promise.all([local.close(),secondary.close()])}
 }
 return {run,close,get lastStats(){return {...stats}}}
}
module.exports={proposals,createRefined,finish}
