// Photo experiment for Node.js + Linux AVX2, pinned to the unmodified v26.2 kernel ABI.
'use strict'
const fs=require('node:fs'),path=require('node:path')
const {spawn}=require("node:child_process")
const TinyVision=require('../../release/tiny-vision-5k-v26.2.js')
const {detector}=require('../pipe.cjs')
const clip=(v,a,b)=>Math.min(b,Math.max(a,v))
function iou(a,b){
 const w=Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x)
 if(w<=0)return 0
 const h=Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y)
 return h<=0?0:w*h/(a.w*a.h+b.w*b.h-w*h)
}
function bound(b,W,H){
 const x=clip(b.x,0,W),y=clip(b.y,0,H)
 return {x,y,w:clip(b.x+b.w,x,W)-x,h:clip(b.y+b.h,y,H)-y,score:b.score}
}
function boxRow(b){return [b.x,b.y,b.w,b.h]}

// v26.2's scan returns 18 floats per peak. Decode the anchor offsets in the
// original frame. Only the highest peaks in a local scan need to reach cluster().
function decode(z,cols,s,ox,oy,maxWidth,top,out){
 for(let n=0;n<Math.min(z.length,18*top);n+=18){
  const k=z[n+5],h=12*s*Math.exp(clip(z[n+4],-1.5,1.5)*.25)
  const w=h*.37*Math.exp(clip(z[n+3],-1.35,maxWidth)/2.25)
  const x=s*(k%cols+1.5+ox+z[n+1])-w/2
  const y=s*(Math.floor(k/cols)+5.5+oy+1.5*z[n+2])-h/2
  out.push({x,y,w,h,score:z[n],s,k,f:z.subarray(n+6,n+18)})
 }
}
const {Worker,workerData,parentPort}=require('node:worker_threads')
const makeNet=()=>new TinyVision(fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v26.bin')))
function kernels(net,p,w,h){
 const k=net.kernels
 k.begin(p,w,h)
 const pixels=Math.ceil(k.base/64)*64,integral=Math.ceil((pixels+p.byteLength)/64)*64
 if(k.top!==integral+4*(w+1)*(h+1)+16)throw Error('Unexpected v26.2 raster layout')
 const r={w,h,pixels,integral,summed:false}
 const nets=[net.grids[0],net.grids[1],net.person.net]
 return jobs=>{
  const out=new Float32Array(jobs.reduce((n,a)=>n+3*(1+a[5]*18),0))
  let at=0
  for(const [s,ox,oy,cols,rows,top] of jobs){
   for(const z of k.scan(r,{s,ox,oy,size:[cols+8,rows+14]},nets)){
    const n=Math.min(z.length,top*18)
    out[at++]=n;out.set(z.subarray(0,n),at);at+=n
   }
  }
  return out
 }
}
// The same worker handles both phases to reuse the image integral.
if(workerData?.expandWorker){
 const net=makeNet(),rank=weights()
 let scan,img,raw,W,H
 parentPort.on('message',({w,h,jobs,encoded,proposals,lane})=>{
  if(encoded){
   raw=unpack(encoded)
   const head=lane<3?net.person.head.detect(raw[lane],img,W,H,-100).map(b=>bound(b,W,H)).filter(b=>b.h>=23&&b.w>=4):[]
   parentPort.postMessage(head)
   return
  }
  if(proposals){
   const rows=describe(net,img,W,H,proposals,raw,lane)
   const candidates=rows.length,keep=[]
   for(const r of rows){
    r.x=new Float16Array(204)
    r.x.set(r.feats)
    if(rank.prior(r.x)<-6)continue
    extra168(r.box,r.near,net,W,H,r.x)
    keep.push(r)
   }
   parentPort.postMessage({candidates,scored:keep.length,all:rankRows(keep,rank,W,H)})
   return
  }
  if(w){
   W=w;H=h
   img=new Uint8Array(workerData.frame,0,4*w*h)
   scan=kernels(net,img,w,h)
  }
  const data=scan(jobs)
  parentPort.postMessage(data,[data.buffer])
 })
}
// Every worker sees the same ordered peaks. Preserve doubles for geometry
// and retain the exact binary32 latent vectors when copying across isolates.
function pack(raw){
 return raw.map(head=>{
  const data=new Float64Array(18*head.length)
  let i=0
  for(const e of head){
   data[i++]=e.x;data[i++]=e.y;data[i++]=e.w;data[i++]=e.h
   data[i++]=e.score;data[i++]=e.s
   data.set(e.f,i);i+=12
  }
  return data
 })
}
function unpack(data){
 return data.map(a=>{
  const head=[]
  for(let i=0;i<a.length;i+=18)
   head.push({x:a[i],y:a[i+1],w:a[i+2],h:a[i+3],score:a[i+4],s:a[i+5],f:a.subarray(i+6,i+18)})
  return head
 })
}
function pool(n){
 const frame=new SharedArrayBuffer(640*640*4)
 const lanes=Array.from({length:n},()=>{
  const t=new Worker(__filename,{workerData:{expandWorker:true,frame}})
  let resolve,reject,broken
  t.on('message',data=>{resolve(data);resolve=reject=null})
  t.on('error',e=>{broken=e;reject?.(e)})
  t.on('exit',()=>{broken??=Error('Scan worker stopped');reject?.(broken)})
  return {ask:msg=>new Promise((ok,no)=>{
   if(broken)return no(broken)
   resolve=ok;reject=no;t.postMessage(msg)
  }),close:()=>t.terminate()}
 })
 return {frame,lanes,close:()=>Promise.all(lanes.map(t=>t.close()))}
}
function sweep(net,p,w,h,cfg,stats,team){
 const local=kernels(net,p,w,h)
 const raw=[[],[],[]],maxWidth=[net.config[17]/100,net.config[15]/100,1.35]
 if(team)new Uint8Array(team.frame).set(p)
 async function scan(jobs,first){
  const n=team?team.lanes.length:1
  const batches=Array.from({length:n},()=>[])
  for(let i=0;i<jobs.length;i++)batches[i%n].push(jobs[i])
  const data=team?await Promise.all(team.lanes.map((l,i)=>l.ask({w:first?w:0,h,jobs:batches[i]}))):[local(jobs)]
  const pos=new Uint32Array(n)
  for(let i=0;i<jobs.length;i++){
   const [s,ox,oy,cols,rows,top]=jobs[i]
   const lane=i%n,a=data[lane]
   let k=pos[lane]
   for(let j=0;j<3;j++){
    const len=a[k++]
    decode(a.subarray(k,k+len),cols,s,ox,oy,maxWidth[j],top,raw[j])
    k+=len
   }
   pos[lane]=k
   stats.scans++
   stats.cells+=cols*rows
   stats.inputCells+=(cols+8)*(rows+14)
  }
 }
 const wide=[]
 for(let s=cfg.start;s&&s<h/9.6;s*=cfg.step){
  const cols=Math.ceil(w/s)-2,rows=Math.ceil(h/s)-10
  if(cols>0&&rows>0)wide.push([s,0,0,cols,rows,38])
 }
 stats.wideScans=wide.length
 const ready=scan(wide,true)
 async function finish(boxes){
  const local=[]
  for(const [j,b] of boxes.entries()){
   const factors=j<cfg.full?[.73,.88,1.06,1.28]:[.82,1.12]
   for(const factor of factors){
    const s=b.h/12*factor
    local.push([s,(b.x+b.w*.5)/s-3.5,(b.y+b.h*.5)/s-7.5,5,5,6])
   }
  }
  await scan(local,false)
  stats.localScans=local.length
  return raw
 }
 return {ready,finish}
}
function best(b,list){
 let ov=0,peer
 for(const q of list){
  const u=iou(b,q)
  if(u>ov){ov=u;peer=q}
 }
 return [ov,peer]
}
function describe(net,p,w,h,proposals,raw,lane){
 const rows=[]
 const n=proposals.reduce((sum,v)=>sum+v.length,0)
 const first=Math.floor(n*lane/4),last=Math.floor(n*(lane+1)/4)
 let index=-1
 for(let src=0;src<4;src++)for(const b of proposals[src]){
  if(++index<first||index>=last)continue
  if(b.h<23||b.w<4)continue
  const x=(b.x+b.w*.5)/w,y=(b.y+b.h*.5)/h
  const feats=[+(src===0),+(src===1),+(src===2),+(src===3),b.h/h,Math.log(b.h),b.w/b.h,
   Math.abs(x-.5),y,Math.min(x,1-x)*w/b.w,Math.min(y,1-y)*h/b.h,net.person.head.score(p,w,h,b,0)]
  const near=[]
  for(let j=0;j<4;j++){
   const [u,e]=best(b,proposals[j])
   const score=u>.15?(j===3?e.score/50000:e.score):-5
   feats.push(u,score,u*score)
  }
  let agree=0
  for(const a of raw){
   const matched=[]
   near.push(matched)
   let peak=-10,top=-10,second=-10,third=-10,fourth=-10,ov=0
   for(const e of a){
    if(e.x>=b.x+b.w||e.x+e.w<=b.x||e.y>=b.y+b.h||e.y+e.h<=b.y)continue
    const q=iou(b,e)
    if(q<.24)continue
    matched.push(e)
    const s=e.score+2*q
    if(s>top){fourth=third;third=second;second=top;top=s;ov=q}
    else if(s>second){fourth=third;third=second;second=s}
    else if(s>third){fourth=third;third=s}
    else if(s>fourth)fourth=s
    if(q>=.45&&e.score>peak)peak=e.score
   }
   if(top>-10)agree++
   feats.push(top,peak,ov,(top+second+third+fourth)/4)
  }
  if(agree)rows.push({box:boxRow(b),feats,near})
 }
 return rows
}
// Pool the 12 latent values across overlapping peaks within each of the
// three heads. Keep the best peak, weighted mean and spread, plus shape,
// displacement and support statistics. No additional calls to scan().
function enrich(raw,b,parts,base){
 const a=features36.fill(0),other=features12.fill(0)
 let peak,best=-1e20,total=0,n=0
 for(const e of raw){
  const ov=iou(b,e)
  if(ov<.25)continue
  const s=e.score+2*ov,z=Math.exp(s*1.4)
  if(s>best){peak=e;best=s}
  total+=z
  if(ov>.45)n++
  for(let j=0;j<12;j++){
   a[j]+=z*e.f[j]
   a[12+j]+=z*e.f[j]*e.f[j]
  }
  const dx=(e.x+e.w*.5-b.x-b.w*.5)/b.w,dy=(e.y+e.h*.5-b.y-b.h*.5)/b.h
  const dw=Math.log(e.w/b.w),dh=Math.log(e.h/b.h),ds=Math.log(12*e.s/b.h)
  other[0]+=z*dx;other[1]+=z*dy;other[2]+=z*dw;other[3]+=z*dh;other[4]+=z*ds
  other[5]+=z*dx*dx;other[6]+=z*dy*dy;other[7]+=z*dw*dw;other[8]+=z*dh*dh;other[9]+=z*ds*ds
 }
 if(peak){
  for(let j=0;j<12;j++){
   a[j]/=total;a[12+j]=Math.sqrt(Math.max(0,a[12+j]/total-a[j]*a[j]));a[24+j]=peak.f[j]
  }
  for(let j=0;j<5;j++){other[j]/=total;other[j+5]=Math.sqrt(Math.max(0,other[j+5]/total-other[j]*other[j]))}
  other[10]=Math.log(total)-1.4*best;other[11]=Math.log(1+n)
 }
 parts.set(a,base);parts.set(other,base+36)
}
// Match the six-place rounding used to save the training candidates.
const round6=t=>Math.round(t*1e6)*1e-6
const features36=new Float64Array(36),features12=new Float64Array(12)
function extra168(box,raw,net,w,h,parts){
 const [left,y,bw,bh]=box.map(round6)
 const b={x:left,y,w:bw,h:bh,cx:left+.5*bw,cy:y+.5*bh}
 const k=net.kernels
 const r={w,h,pixels:Math.ceil(k.base/64)*64}
 for(let j=0;j<3;j++)enrich(raw[j],b,parts,36+48*j)
 parts.set(k.appearance(r,b),180)
}
// One persistent process, one in-flight request. Transport is included in timings.
function verifier(file){
 const proc=spawn(file,[],{stdio:['pipe','pipe','inherit']})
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
const schedule={start:8.25,step:1.36,full:13,limit:28}
function createSearch(cfg){
 const net=makeNet(),team=pool(4)
 const front=detector(path.join(__dirname,'scout'))
 if(!net.kernels)throw Error('v26.2 SIMD kernels required')
 async function gather(p,w,h,stats){
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>640||h>640||
     !(p instanceof Uint8Array||p instanceof Uint8ClampedArray)||p.length!==4*w*h)
   throw RangeError('Expected tightly packed RGBA8, width and height 1–640')
  const start=process.hrtime.bigint(),task=front.run(p,w,h)
  try{
   const {ready,finish}=sweep(net,p,w,h,cfg,stats,team)
   const [{boxes,ns}]=await Promise.all([task,ready])
   stats.frontNs=Number(process.hrtime.bigint()-start)
   const hl=boxes.filter(b=>b.h>=23&&b.w>=4).slice(0,cfg.limit)
   Object.assign(stats,{proposed:boxes.length,checked:hl.length,hlNs:ns})
   const t=process.hrtime.bigint()
   const raw=await finish(hl)
   stats.localNs=Number(process.hrtime.bigint()-t)
   const encoded=pack(raw)
   const proposals=await Promise.all(team.lanes.map((t,lane)=>t.ask({encoded,lane})))
   proposals[3]=hl
   const split=process.hrtime.bigint()
   stats.describeNs=Number(split-t)-stats.localNs
   const groups=await Promise.all(team.lanes.map((t,lane)=>t.ask({proposals,lane})))
   stats.candidates=groups.reduce((s,g)=>s+g.candidates,0)
   stats.scored=groups.reduce((s,g)=>s+g.scored,0)
   const boxesOut=suppress(groups.flatMap(g=>g.all))
   stats.rankNs=Number(process.hrtime.bigint()-split)
   return boxesOut
  }finally{net.kernels.end()}
 }
 return {gather,close:()=>Promise.all([front.finish(),team?.close()])}
}
function weights(){
 const bytes=fs.readFileSync(path.join(__dirname,'head.f16'))
 const data=Float32Array.from(new Float16Array(bytes.buffer,bytes.byteOffset,bytes.length/2))
 let offset=0
 function read(n){offset+=n;return data.subarray(offset-n,offset)}
 const linear=read(37),mean=read(204),inv=read(204)
 const layers=[[204,80],[80,48],[48,6]].map(([n,m])=>({n,m,b:read(m),w:read(n*m),y:new Float64Array(m)}))
 if(offset!==data.length)throw Error('Unexpected ranker length')
 function prior(x){
  let z=linear[0]
  for(let j=0;j<36;j++)z+=linear[j+1]*x[j]
  return z
 }
 const input=new Float64Array(204)
 function forward(values){
  for(let j=0;j<204;j++)input[j]=clip((values[j]-mean[j])*inv[j],-7,7)
  let x=input
  for(const {n,m,b,w,y} of layers){
   for(let i=0;i<m;i++){
    let z=b[i]
    for(let k=i*n,j=0;j<n;j++)z+=x[j]*w[k+j]
    y[i]=m===6?z:Math.max(0,z)
   }
   x=y
  }
  return x
 }
 return {prior,forward}
}
function adjust(b,off,scale,W,H){
 const delta=j=>clip(off[j+2]/4,-.32,.32)*scale
 const x=clip(b.x+b.w*delta(0),0,W), y=clip(b.y+b.h*delta(1),0,H)
 const w=Math.min(W-x,b.w*(1+delta(2))),h=Math.min(H-y,b.h*(1+delta(3)))
 return {x,y,w,h}
}
function rankRows(rows,net,W,H){
 const all=[]
 for(const r of rows){
  const d=net.forward(r.x)
  const z=d[0]+.6*(d[1]-1.5)
  if(z< -4.6)continue
  const [x,y,w,h]=r.box
  const b=adjust({x,y,w,h},d,.88,W,H)
  if(b.w<=0||b.h<=0)continue
  all.push({...b,score:z,a:d[0],quality:d[1],prior:net.prior(r.x)})
 }
 return all
}
function suppress(all){
 all.sort((a,b)=>b.score-a.score)
 const keep=[]
 for(const b of all){
  if(!keep.some(q=>iou(q,b)>=.60))keep.push(b)
  if(keep.length===24)break
 }
 return keep
}
function finish(rows,c,W,H){
 const hits=[]
 for(const r of rows){
  const u=r.extra
  const cnn=clip(u[0],-4,4)+.8*(u[1]-1.5)
  const score=r.a+c.q*(r.quality-1.5)+c.gain*cnn+c.prior*r.prior
  if(score<c.cut)continue
  const b=adjust(r,u,c.loc,W,H)
  if(b.w>0&&b.h>0)hits.push({...b,score,label:'person'})
 }
 hits.sort((a,b)=>b.score-a.score)
 const keep=[]
 for(const b of hits)if(!keep.some(q=>iou(q,b)>=c.nms))keep.push(b)
 return keep
}
function createExpanded({collect=false,cfg=schedule,binary=path.join(__dirname,'verify-boxes')}={}){
 const c=collect?null:require('./calibration.json')
 const stage=createSearch(cfg),secondary=verifier(binary)
 let stats={},busy=false,closed=false
 async function run(p,w,h){
  if(busy||closed)throw Error('One image at a time on an open detector')
  busy=true
  try{
   stats={scans:0,cells:0,inputCells:0}
   const proposals=await stage.gather(p,w,h,stats)
   const boxes=collect?proposals:proposals.filter(b=>b.score>=c.gate)
   stats.verified=boxes.length
   const start=process.hrtime.bigint()
   await secondary.apply(p,w,h,boxes)
   stats.verifyNs=Number(process.hrtime.bigint()-start)
   return collect?boxes:finish(boxes,c,w,h)
  }finally{busy=false}
 }
 async function close(){
  if(busy)throw Error('Finish active frame before closing')
  if(!closed){closed=true;await Promise.all([stage.close(),secondary.close()])}
 }
 return {run,close,get lastStats(){return {...stats}}}
}
module.exports={createExpanded}
