// The original B branch remains intact. Apply four retrained filters and
// their reflected copies to B4, then combine with the eight original pairs.
'use strict'
const assert=require('node:assert/strict')
const fs=require('node:fs')
const {api,digest}=require('../wide26/trace.cjs')
const {batch}=require('../wide26/batch.cjs')
const {tap}=require('./tap.cjs')
const silu=x=>x/(1+Math.exp(-x))
function decode(buf){
 assert.equal(buf.length,120)
 const kernel=new Float32Array(48*8),bias=new Float32Array(4)
 for(let j=0;j<4;j++){
  const scale=2**((buf[72+j]-128)/16)
  bias[j]=buf.readInt8(76+j)/64
  for(let k=0;k<48;k++){
   const pos=(48*j+k)*3
   const q=(buf.readUInt16LE(pos>>3)>>(pos&7))&7
   kernel[8*k+j]=kernel[8*(k^8)+4+j]=(q>=4?q-8:q)*scale
  }
 }
 const head=new Float32Array(60),offset=new Float32Array(5)
 for(let j=0;j<5;j++){
  const scale=2**((buf[110+j]-128)/16)
  offset[j]=buf.readInt8(115+j)/(j?48:16)
  for(let i=0;i<12;i++){
   const v=(buf[80+6*j+(i>>1)]>>(4*(i&1)))&15
   head[12*j+i]=(v>=8?v-16:v)*scale
  }
 }
 assert.equal(offset[1],0,'Horizontal offset bias must vanish under reflection')
 return {kernel,bias,head,offset}
}
function conv(a,idx,width,k,b,out){
 let v0=b[0],v1=b[1],v2=b[2],v3=b[3],v4=v0,v5=v1,v6=v2,v7=v3
 for(let j=0,t=0;j<3;j++){
  const start=idx+j*width*32
  for(let i=start;i<start+16;i++,t+=8){
   const v=a[i]
   v0+=k[t]*v;v1+=k[t+1]*v;v2+=k[t+2]*v;v3+=k[t+3]*v
   v4+=k[t+4]*v;v5+=k[t+5]*v;v6+=k[t+6]*v;v7+=k[t+7]*v
  }
 }
 out[0]=silu(v0);out[1]=silu(v1);out[2]=silu(v2);out[3]=silu(v3)
 out[4]=silu(v4);out[5]=silu(v5);out[6]=silu(v6);out[7]=silu(v7)
}
function project({kernel,bias,head,offset},a,b,W,H,s){
 const limit=60,top=new Int32Array(limit),scores=new Float32Array(limit)
 const r=new Float32Array(8)
 let count=0
 for(let i=0,j=0;i<W*H;i++,j+=16){
  conv(a,j,W,kernel,bias,r)
  let z=offset[0]
  for(let t=0;t<8;t++)z+=head[t]*(b[j+t]+b[j+t+8])
  for(let t=0;t<4;t++)z+=head[t+8]*(r[t]+r[t+4])
  z=Math.fround(z)
  if(count===limit&&z<=scores[limit-1])continue
  let k=Math.min(limit-1,count)
  while(k&&z>scores[k-1]){scores[k]=scores[k-1];top[k]=top[k-1];k--}
  scores[k]=z;top[k]=i
  if(count<limit)count++
 }
 const out=[]
 for(let i=0;i<count;i++){
  const k=top[i],j=k*16
  conv(a,j,W,kernel,bias,r)
  const v=offset.slice(),f=new Float32Array(12)
  for(let t=0;t<12;t++){
   const left=t<8?b[j+t]:r[t-8],right=t<8?b[j+t+8]:r[t-4]
   const sum=left+right,dif=left-right
   if(t<8)f[t]=sum*.5
   if(t<4)f[8+t]=Math.abs(dif)*.5
   for(let l=1;l<=4;l++)v[l]+=head[12*l+t]*(l===1?dif:sum)
  }
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,v[4]))/4)
  const w=h*.5*Math.exp(Math.max(-2.5,Math.min(2.5,v[3]))/2.25)
  out.push({x:s*(k%W+1.5+v[1])-w/2,y:s*(Math.floor(k/W)+5.5+1.5*v[2])-h/2,
    w,h,s,score:scores[i],f})
 }
 return out
}
function peaks(model,p,w,h,raw,base,side){
 const items=api.scalePeaks(model.person,p,w,h,raw,model.config[12],model.config[13],side?32:20)
 return items.map(q=>{
  const x=api.peakVector(p,w,h,q.b,q,items,base,true)
  const z=api.scaleScore(x,model.rank[1])
  const b={...q.b,patch:q.b.score,score:z,q:q.q,peak:q.x[0],mass:q.x[20]}
  if(side){
   b.likelihood=api.headLikelihood(p,w,h,b,model.headWeights)
   b.stats=q.x.slice(0,40)
  }
  return b
 })
}
function extract(engine,p,w,h,heads,config=null,projection=project){
 const model=engine.model
 const raw=heads.map(()=>[]),old=[]
 const original=engine.run(p,w,h,(a,b,W,H,s,top)=>{
  for(let i=0;i<heads.length;i++)raw[i].push(...projection(heads[i],a,b,W,H,s))
  old.push(...api.hypotheses(top,W+8,s,0,0,model.config[15]/100))
 })
 const base=original.filter(b=>b.score>=.7)
 if(config&&base.length<config.peers&&base.length<config.minimum&&
   !(config.verify&&base.some(b=>b.score<config.protect/100&&b.w/b.h>=config.aspect/100))){
  return {original,legacy:[],side:heads.map(()=>[])}
 }
 return model.accelerate(p,w,h,()=>({
  original,legacy:peaks(model,p,w,h,old,base,false),
  side:raw.map(z=>peaks(model,p,w,h,z,base,true))
 }))
}
function make(...files){
 const engine=tap(),blobs=files.map(file=>fs.readFileSync(file))
 const heads=blobs.map(decode),hashes=blobs.map(digest)
 return (row,p)=>JSON.stringify({id:row.id,hashes,...extract(engine,p,row.width,row.height,heads)})
}
module.exports={decode,conv,project,extract}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
