// Photo experiment for Node.js + Linux AVX2, pinned to the unmodified v26.2 kernel ABI.
'use strict'
const fs=require('node:fs'),path=require('node:path')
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
function sweep(net,p,w,h,hl,stats){
 const k=net.kernels
 // begin copies RGBA, registers a Raster used by head.detect and reserves the
 // integral buffer. Match Kernels.alloc alignment, checking against its top.
 k.begin(p,w,h)
 const pixels=Math.ceil(k.base/64)*64,integral=Math.ceil((pixels+p.byteLength)/64)*64
 if(k.top!==integral+4*(w+1)*(h+1)+16)throw Error('Unexpected v26.2 raster layout')
 const r={w,h,pixels,integral,summed:false}
 // A shares its first two convolutions with B, and its first three with base.
 const nets=[net.grids[0],net.grids[1],net.person.net]
 const raw=[[],[],[]],maxWidth=[net.config[17]/100,net.config[15]/100,1.35]
 function scan(s,ox,oy,cols,rows,top){
  if(cols<1||rows<1)return
  const z=k.scan(r,{s,ox,oy,size:[cols+8,rows+14]},nets)
  for(let j=0;j<3;j++)decode(z[j],cols,s,ox,oy,maxWidth[j],top,raw[j])
  stats.scans++
  stats.cells+=cols*rows
  stats.inputCells+=(cols+8)*(rows+14)
 }
 {
  for(const b of hl){
   for(const factor of [.73,.88,1.06,1.28]){
    const s=b.h/12*factor
    scan(s,(b.x+b.w*.5)/s-3.5,(b.y+b.h*.5)/s-7.5,5,5,7)
   }
  }
 }
 stats.localScans=stats.scans
 return raw
}
function best(b,list){
 let ov=0,peer
 for(const q of list){
  const u=iou(b,q)
  if(u>ov){ov=u;peer=q}
 }
 return [ov,peer]
}
function describe(net,p,w,h,hl,raw){
 const heads=raw.map(a=>net.person.head.detect(a,p,w,h,-100).map(b=>bound(b,w,h)).filter(b=>b.h>=23&&b.w>=4))
 const proposals=[...heads,hl]
 const rows=[]
 for(let src=0;src<4;src++)for(const b of proposals[src]){
  if(b.h<23||b.w<4)continue
  const x=(b.x+b.w*.5)/w,y=(b.y+b.h*.5)/h
  const feats=[+(src===0),+(src===1),+(src===2),+(src===3),b.h/h,Math.log(b.h),b.w/b.h,
   Math.abs(x-.5),y,Math.min(x,1-x)*w/b.w,Math.min(y,1-y)*h/b.h,net.person.head.score(p,w,h,b,0)]
  const peers=[]
  for(let j=0;j<4;j++){
   const [u,e]=best(b,proposals[j])
   const score=u>.15?(j===3?e.score/50000:e.score):-5
   feats.push(u,score,u*score)
   peers.push(u>.33?boxRow(e):null)
  }
  let agree=0
  for(const a of raw){
   let peak=-10,top=-10,second=-10,third=-10,fourth=-10,ov=0
   for(const e of a){
    const q=iou(b,e)
    if(q<.24)continue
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
  if(agree)rows.push({box:boxRow(b),feats,peers})
 }
 return rows
}
function createHybrid({mode='local',collect=true}={}){
 if(mode!=='local'||!collect)throw RangeError('Only local candidate collection is supported')
 const net=new TinyVision(fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v26.bin')))
 if(!net.kernels)throw Error('v26.2 SIMD kernels are required')
 const front=detector(path.join(__dirname,'../hybrid/propose'))
 let stats={},busy=false,closed=false
 async function run(data,w,h,select){
  if(closed||busy)throw Error('Run one frame at a time on an open detector')
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>640||h>640||
    !(data instanceof Uint8Array||data instanceof Uint8ClampedArray)||data.length!==4*w*h)
   throw RangeError('Expected tightly packed RGBA8, width and height 1–640')
  busy=true
  try{
   const {boxes,ns}=await front.run(data,w,h)
   const hl=boxes.filter(b=>b.h>=23&&b.w>=4).slice(0,20)
   stats={proposed:boxes.length,checked:hl.length,hlNs:ns,scans:0,cells:0,inputCells:0}
   const raw=sweep(net,data,w,h,hl,stats)
   const rows=describe(net,data,w,h,hl,raw)
   stats.candidates=rows.length
   // Compute the extra features only after the selection and NMS pass.
   const chosen=select?select(rows,w,h):rows
   for(const row of chosen){
    const original=row.source||row
    row.enhanced=enhanced(original.feats,extra168(original.box,raw,net,w,h))
    delete row.source
   }
   return chosen
  } finally{net.kernels.end();busy=false}
 }
 async function close(){
  if(busy)throw Error('Wait for the active frame before closing')
  if(!closed){closed=true;await front.finish()}
 }
 return {run,close,get lastStats(){return {...stats}}}
}
// Pool the 12 latent values across overlapping peaks within each of the
// three heads. Keep the best peak, weighted mean and spread, plus shape,
// displacement and support statistics. No additional calls to scan().
function enrich(raw,b){
 const a=new Float64Array(36),other=new Float64Array(12)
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
 return [...a,...other]
}
// Match the six-place rounding used to save the training candidates.
const round6=t=>+t.toFixed(6)
function extra168(box,raw,net,w,h){
 const [left,y,bw,bh]=box.map(round6)
 const b={x:left,y,w:bw,h:bh,cx:left+.5*bw,cy:y+.5*bh}
 const k=net.kernels
 const r={w,h,pixels:Math.ceil(k.base/64)*64}
 const parts=new Float16Array(168)
 for(let j=0;j<3;j++)parts.set(enrich(raw[j],b),48*j)
 parts.set(k.appearance(r,b),144)
 return parts
}
const local=require('./local.json')
function enhanced(feats,parts){
 const m=require('./delta.json'),x=feats.map(round6)
 let boost=local.base
 for(const tree of local.trees){
  let n=tree[0]
  while(n.length>1)n=tree[x[n[0]]<=n[1]?n[2]:n[3]]
  boost+=n[0]
 }
 let z=m.intercept
 for(let j=0;j<204;j++){
  const f=j<36?x[j]:parts[j-36]
  z+=Math.max(-12,Math.min(12,(f-m.center[j])/m.scale[j]))*m.weights[j]
 }
 return (2*z+boost)/3
}
module.exports={createHybrid,sweep,extra168,enhanced}
