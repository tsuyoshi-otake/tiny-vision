// A second int4 projection reads all of B's cells, before the old head
// throws any of them away. Only the new top cells require four regressions.
'use strict'
const fs=require('node:fs'),assert=require('node:assert/strict')
const {api,instrument,digest}=require('./trace.cjs')
const {batch}=require('./batch.cjs')
function readHead(bytes){
 assert.equal(bytes.length,30)
 const head=new Float32Array(40),bias=new Float32Array(5)
 for(let j=0;j<5;j++){
  const scale=2**((bytes[20+j]-128)/16)
  bias[j]=(bytes[25+j]<<24>>24)/(j?48:16)
  for(let i=0;i<8;i++){
   const k=8*j+i,x=(bytes[k>>1]>>((k&1)*4))&15
   head[k]=(x>=8?x-16:x)*scale
  }
 }
 return {head,bias}
}
function project({head,bias},a,W,H,s,ratio,limit){
 const n=W*H,top=new Int32Array(limit),scores=new Float32Array(limit)
 let count=0
 for(let i=0,k=0;i<n;i++,k+=16){
  let z=bias[0]
  for(let t=0;t<8;t++)z+=head[t]*(a[k+t]+a[k+t+8])
  z=Math.fround(z)
  if(count===limit&&z<=scores[limit-1])continue
  let j=Math.min(limit-1,count)
  while(j>0&&scores[j-1]<z){scores[j]=scores[j-1];top[j]=top[j-1];j--}
  scores[j]=z;top[j]=i
  if(count<limit)count++
 }
 const out=[]
 for(let i=0;i<count;i++){
  const k=top[i]*16
  const v=bias.slice(),f=new Float32Array(12)
  for(let t=0;t<8;t++){
   const sum=a[k+t]+a[k+t+8],dif=a[k+t]-a[k+t+8]
   f[t]=sum*.5
   if(t<4)f[8+t]=Math.abs(dif)*.5
   for(let j=1;j<=4;j++)v[j]+=head[8*j+t]*(j===1?dif:sum)
  }
  const h=12*s*Math.exp(Math.max(-1.5,Math.min(1.5,v[4]))/4)
  const w=h*ratio*Math.exp(Math.max(-2.5,Math.min(2.5,v[3]))/2.25)
  const x=s*(top[i]%W+1.5+v[1]),y=s*(Math.floor(top[i]/W)+5.5+v[2]*1.5)
  out.push({x:x-w/2,y:y-h/2,w,h,score:scores[i],s,f})
 }
 return out
}
// Keep raw cluster evidence available even if the v25.3 verifier rejected a
// detection. Never let the new branch alter the original neighborhood.
function summarize(net,p,w,h,raw,base,cap){
 const peaks=api.scalePeaks(net.person,p,w,h,raw,net.config[12],net.config[13],cap)
 return peaks.map(q=>{
  const x=api.peakVector(p,w,h,q.b,q,peaks,base,true)
  const z=api.scaleScore(x,net.rank[1])
  return {...q.b,patch:q.b.score,score:z,peak:q.x[0],strength:q.x[1],mass:q.x[20],votes:q.x[21],q:q.q}
 })
}
function proposals(engine,p,w,h,heads,settings){
 const model=engine.model
 const {ratio,limit,cap}=settings
 const branches=heads.map(()=>[]),old=[]
 const original=engine.run(p,w,h,{threshold:-10},(a,W,H,s,top)=>{
  for(const [j,head] of heads.entries())branches[j].push(...project(head,a,W,H,s,ratio[j],limit))
  old.push(...api.hypotheses(top,W+8,s,0,0,model.config[15]/100))
 })
 const base=original.filter(b=>b.score>=.7)
 const [legacy,...wide]=model.accelerate(p,w,h,()=>[old,...branches].map(raw=>summarize(model,p,w,h,raw,base,cap)))
 return {original,legacy,wide}
}
function make(file,control){
 const engine=instrument()
 const files=[file,control].filter(Boolean).map(x=>fs.readFileSync(x))
 const hashes=files.map(digest),heads=files.map(readHead)
 const settings={ratio:[.74,.37].slice(0,heads.length),limit:60,cap:20}
 return (row,p)=>JSON.stringify({id:row.id,settings,hashes,...proposals(engine,p,row.width,row.height,heads,settings)})
}
module.exports={readHead,project,proposals,make}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
