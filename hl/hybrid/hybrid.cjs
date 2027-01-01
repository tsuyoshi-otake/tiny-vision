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
function sweep(net,p,w,h,hl,mode,stats){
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
 if(mode!=='coarse'){
  for(const b of hl){
   for(const factor of [.73,.88,1.06,1.28]){
    const s=b.h/12*factor
    scan(s,(b.x+b.w*.5)/s-3.5,(b.y+b.h*.5)/s-7.5,5,5,7)
   }
  }
 }
 stats.localScans=stats.scans
 if(mode!=='local'){
  // A sparse pass can nominate people even when HL returned no proposals.
  for(let s=mode==='rescue'?8.5:6.75;s<h/9.6;s*=mode==='rescue'?1.36:1.28)
   scan(s,0,0,Math.ceil(w/s)-2,Math.ceil(h/s)-10,50)
 }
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
function createHybrid({mode=require('./rank.json').defaultMode,collect=false}={}){
 if(!['local','hybrid','coarse','rescue'].includes(mode))throw RangeError('Invalid mode')
 const net=new TinyVision(fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v26.bin')))
 if(!net.kernels)throw Error('v26.2 SIMD kernels are required')
 const model=collect?null:require('./rank.json')[mode]
 if(!collect&&!model)throw Error('Missing ranker for '+mode)
 const front=mode==='coarse'?null:detector(path.join(__dirname,'propose'))
 let stats={},busy=false,closed=false
 async function run(data,w,h){
  if(closed||busy)throw Error('Run one frame at a time on an open detector')
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>640||h>640||
    !(data instanceof Uint8Array||data instanceof Uint8ClampedArray)||data.length!==4*w*h)
   throw RangeError('Expected tightly packed RGBA8, width and height 1–640')
  busy=true
  try{
   const {boxes,ns}=front?await front.run(data,w,h):{boxes:[],ns:0}
   const hl=boxes.filter(b=>b.h>=23&&b.w>=4).slice(0,20)
   stats={proposed:boxes.length,checked:hl.length,hlNs:ns,scans:0,cells:0,inputCells:0}
   const raw=sweep(net,data,w,h,hl,mode,stats)
   const rows=describe(net,data,w,h,hl,raw)
   stats.candidates=rows.length
   return collect?rows:rank(rows,model,w,h)
  } finally{net.kernels.end();busy=false}
 }
 async function close(){
  if(busy)throw Error('Wait for the active frame before closing')
  if(!closed){closed=true;await front?.finish()}
 }
 return {run,close,get lastStats(){return {...stats}}}
}
module.exports={createHybrid}

function dot(x,w){
 let s=w[x.length]
 for(let i=0;i<x.length;i++)s+=w[i]*x[i]
 return s
}
function rank(rows,m,W,H){
 const hits=[]
 for(const {box,feats,peers} of rows){
  const x=feats.map(t=>+t.toFixed(6))
  let z=m.coeff?dot(x,m.coeff):0
  if(m.trees){
   z+=m.base
   for(const tree of m.trees){
    let n=tree[0]
    while(n.length>1)n=tree[x[n[0]]<=n[1]?n[2]:n[3]]
    z+=n[0]
   }
   if(m.coeff)z*=.5
  }
  if(z<m.cut)continue
  const near=peers.filter(Boolean)
  const b=box.map((v,j)=>{
   const mean=near.reduce((sum,q)=>sum+q[j],0)/near.length
   const diff=m.offset?clip(dot(x,m.corr[j]),-.21,.21)*box[2+j%2]:0
   return v+(mean-v)*m.blend+diff
  })
  const candidate=bound({x:b[0]-m.expand*b[2],y:b[1]-.018*b[3],
   w:b[2]*(1+2*m.expand),h:b[3]*1.036,score:z},W,H)
  if(candidate.w>0&&candidate.h>0)hits.push({...candidate,label:'person'})
 }
 hits.sort((a,b)=>b.score-a.score)
 const out=[]
 for(const b of hits)if(!out.some(e=>iou(b,e)>=m.nms))out.push(b)
 return out
}
