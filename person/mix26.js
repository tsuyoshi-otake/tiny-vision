// Photo-only T27M. Keep the experimental implementation in train/tail27
// independent for parity tests. No filesystem, dynamic code or training state.
const photoMix=(()=>{
const DIM=115
function decode(b){
 const data=new DataView(b.buffer,b.byteOffset,b.byteLength)
 if(data.getUint32(4805)!==0x5432374d||checksum25(b.subarray(0,4996))!==data.getUint32(4996,true))
  throw Error('Invalid T27M weights or checksum')
 const head=readHead(b.subarray(4809,4839))
 const [ratio,limit,cap]=b.subarray(4839,4842)
 const table=Array.from(b.subarray(4842,4862))
 // Each flip flag uses one bit. The remaining bits store the recovery rule.
 const [peers,margin,overlap,nms]=[4,9,14,19].map(i=>{
  const n=table[i]>>1
  table[i]&=1
  return n
 })
 const [threshold,suppress,vote,minimum,protect,align,mask]=b.subarray(4862,4869)
 const weights=Array.from({length:DIM},(_,j)=>data.getInt8(4869+j)*2**((b[4984+Math.floor(j/15)]-128)/12))
 const bias=data.getFloat32(4992,true)
 const validPercent=x=>x>0&&x<=100
 if(!peers||![overlap,nms,suppress,vote,align,threshold].every(validPercent)||
    ![37,74].includes(ratio)||!limit||limit>60||!cap||cap>64||!minimum||
    !(mask&1)||mask>=128||!Number.isFinite(bias))throw Error('Invalid T27M settings')
 for(let i=0;i<table.length;i+=5)
  if(!table[i]||!table[i+1]||table[i+2]>50||table[i+3]<24||table[i+3]>64)
   throw Error('Invalid T27M transform')
 return {head,ratio:ratio/100,limit,cap,table,threshold,vote,minimum,protect,align,mask,
         weights,bias,nms:suppress,recovery:{peers,margin,overlap,nms}}
}

function readHead(bytes){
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
 const peaks=scalePeaks(net.person,p,w,h,raw,net.config[12],net.config[13],cap)
 return peaks.map(q=>{
  const x=peakVector(p,w,h,q.b,q,peaks,base,true)
  const z=scaleScore(x,net.rank[1])
  return {...q.b,patch:q.b.score,score:z,peak:q.x[0],strength:q.x[1],mass:q.x[20],votes:q.x[21],q:q.q}
 })
}

function coords(size,pad,n,flip){
 const offset=new Int32Array(n+pad*2),next=new Int32Array(n+pad*2)
 const frac=new Float64Array(n+pad*2)
 const mirror=i=>{const j=((i%(2*size))+2*size)%(2*size);return j<size?j:2*size-1-j}
 for(let k=0;k<offset.length;k++){
  const x=((flip?n-1-(k-pad):k-pad)+.5)*size/n-.5,i=Math.floor(x)
  offset[k]=mirror(i);next[k]=mirror(i+1);frac[k]=x-i
 }
 return [offset,next,frac]
}
function transform(p,w,h,sx,sy,border,flip,kernels){
 const reduction=Math.max(1,Math.sqrt(w*h*(sx/100)*(sy/100)*(1+border/50)**2/1190000))
 const u=Math.max(1,Math.round(w*sx/100/reduction)),v=Math.max(1,Math.round(h*sy/100/reduction))
 const dx=Math.round(u*border/100),dy=Math.round(v*border/100),W=u+dx*2,H=v+dy*2
 const data=kernels?.mixPixels(p,w,h,W,H,dx,dy,flip)??draw()
 function draw(){
  const [left,right,fx]=coords(w,dx,u,flip),[up,down,fy]=coords(h,dy,v,false)
  const data=new Uint8Array(4*W*H)
  for(let y=0,k=0;y<H;y++)for(let x=0;x<W;x++,k+=4){
   const i=4*(up[y]*w+left[x]),j=4*(up[y]*w+right[x]),t=4*(down[y]-up[y])*w
   const a=fx[x],b=fy[y]
   for(let c=0;c<3;c++)data[k+c]=Math.round((1-b)*((1-a)*p[i+c]+a*p[j+c])+b*((1-a)*p[i+t+c]+a*p[j+t+c]))
   data[k+3]=255
  }
  return data
 }
 function restore(box){
  const x=((flip?W-box.x-box.w:box.x)-dx)*w/u,y=(box.y-dy)*h/v
  const X=Math.max(x,0),Y=Math.max(y,0)
  return {x:X,y:Y,w:Math.min(w,x+box.w*w/u)-X,h:Math.min(h,y+box.h*h/v)-Y,score:box.score,label:'person'}
 }
 return {data,W,H,restore}
}
// A transformed view is independent. Never update the tracker in a helper.
function transformed(model,p,w,h,source,assist){
 const [sx,sy,border,minHeight,flip]=model.mix.table.slice((source-1)*5,source*5)
 const {data,W,H,restore}=transform(p,w,h,sx,sy,border,flip,model.kernels)
 const finish=boxes=>boxes.map(restore).filter(b=>b.w>0&&b.h>0)
 const run=()=>model.run(data,W,H,{minHeight,threshold:-10,mix:false})
 if(!assist)return finish(run())
 return prepare(model,data,W,H,minHeight,assist).then(memo=>{
  if(!memo)return finish(run())
  const boxes=model.accelerate(data,W,H,()=>runViews(model.person,
   model.photoViews(data,W,H,-10,minHeight,true,true,false,
    rasterOf(data)?fine=>memo.pyramids.get(fine):null,rasterOf(data)?memo:null)))
  return finish(boxes)
 })
}

const clamp=(x,min,max)=>Math.max(min,Math.min(x,max))
const logit=x=>1/(1+Math.exp(-x))
const score=x=>clamp(x,-5,6)
function vector(model,p,w,h,b,source,views,base,looks){
 const cx=b.x+b.w/2,cy=b.y+b.h/2,ar=b.w/b.h,ratio=Math.log(ar)
 const rel=b.h/h,middle=cy/h-.5
 const edge=Math.min(b.x,w-b.x-b.w)/b.w,top=b.y/b.h,bottom=(h-b.y-b.h)/b.h
 const sm=Math.log(b.h/75),wide=ratio-Math.log(.5)
 const v=[score(b.score),logit(b.score),Math.min(0,b.score),Math.log(rel),rel,sm,
  Math.abs(wide),wide,ar,Math.abs(middle),middle,Math.abs(cx/w-.5),
  clamp(edge,-1,1),clamp(top,-1,1),clamp(bottom,-1,1),+(edge<.05),+(top<.05),+(bottom<.05),
  Math.log1p(base.length),+(base.length===0),+(sm<0),+(ar>.5)]
 const key=[b.x,b.y,b.w,b.h].join(',')
 if(!looks.has(key)){
  const head=headLikelihood(p,w,h,b,model.headWeights)
  const patch=model.person.head.score(p,w,h,b,0)
  looks.set(key,[head,patch])
 }
 const [head,patch]=looks.get(key)
 v.push(score(head),logit(head),score(patch),logit(patch),score(head)*rel,score(head)*wide,
  score(b.score)*wide,score(b.score)*rel,score(b.score)*+(sm<0))
 let sum=0,strong=0,agreements=0,maximum=0,close=0,neighborhood=0,aligned=0
 let own=0,group=0,above=0,largest=-10,same=0,siblings=0
 for(const [i,items] of views.entries()){
  let best=0,ref=null,other=0
  for(const a of items){
   const u=iou(b,a)
   if(b!==a)other=Math.max(other,u)
   if(u>best){ref=a;best=u}
   if(u>.5&&i<5){
    sum+=u*logit(a.score)
    if(a.score>=.7){strong++;largest=Math.max(largest,a.score)}
   }
   if(i>=5||a.score<.7||u>.25)continue
   const dx=(a.x+.5*a.w-cx)/b.h,dy=(a.y+.5*a.h-cy)/b.h,dh=Math.log(a.h/b.h)
   const mass=Math.exp(-5*dh*dh-9*dy*dy)
   const z=Math.exp(-dx*dx)*mass
   close=Math.max(close,z);neighborhood+=z;aligned+=mass
   above+=Math.exp(-4*dx*dx-4*dh*dh)*+(dy<0)
   same+=Math.exp(-5*dh*dh)
   siblings=Math.max(siblings,mass)
   group++
  }
  const z=ref?score(ref.score):0
  v.push(+(source===i),best,best*z,best*logit(z),+(best>.5&&ref.score>=.7),best*best,
    best*(ref?Math.log(ref.w/b.w):0),best*(ref?Math.log(ref.h/b.h):0))
  if(i!==source&&i<5){maximum=Math.max(maximum,best);agreements+=best}
  if(i>=5){
   const a=ref||{}
   v.push(...[a.peak,a.strength,a.mass,a.votes,a.patch,a.q].map(x=>best*score(x||0)))
  }
  if(source===i)own=other
 }
 v.push(own,sum,Math.log1p(sum),strong,Math.log1p(strong),agreements,maximum,close,
   Math.log1p(neighborhood),Math.log1p(aligned),Math.log1p(above),Math.log1p(same),siblings,
   Math.log1p(group),score(largest),+(strong===0))
 if(v.length!==DIM)throw Error('Invalid photo descriptor')
 return Float32Array.from(v)
}
// Can the last serial transform (view 3) affect a single decision?
// Use only the shipped vote and suppression rules. See REPLAY26.1.md for
// the area bounds. Round in favour of running the view at every boundary.
function needsThird(views,base,c){
 if(c.mask!==127||c.vote!==50||c.nms!==30)return true
 // The proof needs positive areas. A clipped primary can be off-screen.
 if(base.some(p=>!(p.w>0&&p.h>0)))return true
 for(const b of base){
  if(b.h<c.minimum||b.score>=c.protect/50)continue
  let votes=0
  for(const i of [2,4,5])if(views[i].some(a=>a.w>0&&a.h>0&&iou(a,b)>=.5))votes++
  if(votes===1)return true
 }
 const area=b=>b.w*b.h
 const intersection=(a,b)=>Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*
                            Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 // A new box from view 3 needs two known votes. A box from a known
 // view can count itself here, but still needs one other known vote.
 // A primary cannot vote for an addition without also suppressing it.
 // Precompute the tightest area bound against all primaries once per
 // voter. This keeps the test quadratic even on crowded photos.
 const voters=views.slice(1).map(v=>v.filter(b=>b.w>0&&b.h>0&&b.score>=.7).map(q=>{
  const size=area(q)
  let bound=Infinity
  for(const p of base)bound=Math.min(bound,2*size/3+3*area(p)/13-intersection(p,q))
  return {q,size,bound}
 }))
 for(let i=1;i<voters.length;i++)for(const a of voters[i])
  for(let j=0;j<i;j++)for(const b of voters[j]){
   const A=a.size,B=b.size,eps=1e-7*(1+A+B)
   const min=Math.max(.5*Math.max(A,B),A+B-3*intersection(a.q,b.q))
   if(min>2*Math.min(A,B)+eps)continue
   if(4*min/39<=Math.min(a.bound,b.bound)+eps)return true
  }
 return false
}

// Two different views must vote. Weak boxes can corroborate a primary,
// but only strong boxes may vote for a new detection.
function supported(b,views,source,vote){
 let count=0
 for(let i=source?0:2;i<(source?7:6);i++){
  if(i===source)continue
  if(views[i].some(a=>(!source||a.score>=.7)&&iou(a,b)>=vote)&&++count===2)return true
 }
 return false
}
function consensus(model,p,w,h,streams,base){
 const c=model.mix,overlap=c.nms/100,alignment=c.align/100,vote=c.vote/100
 const views=streams.map((v,i)=>c.mask&(1<<i)?v:[])
 const valid=views.map(v=>v.filter(b=>b.w>0&&b.h>0))
 const primary=valid[0].filter(b=>b.score>=.7)
 const kept=[]
 for(const b of primary){
  if(b.h>=c.minimum&&b.score<c.protect/50&&!supported(b,valid,0,vote))continue
  kept.push({...b,score:1+b.score})
 }
 // Apply necessary conditions before extracting the 115 features. Leave
 // all seven original streams intact as evidence for the remaining boxes.
 const pending=[]
 for(let source=1;source<=4;source++)for(const b of valid[source]){
  if(b.score<.7||primary.some(a=>iou(a,b)>=overlap))continue
  if(!kept.some(a=>Math.abs(a.h/b.h-1)<1.5*alignment&&Math.abs(a.y-b.y)<alignment*b.h))continue
  if(supported(b,valid,source,vote))pending.push({b,source})
 }
 if(!pending.length)return kept
 const additions=model.accelerate(p,w,h,()=>{
  const looks=new Map(),out=[]
  for(const {b,source} of pending){
   const x=vector(model,p,w,h,b,source,views,base,looks)
   let z=c.bias
   for(let i=0;i<DIM;i++)z+=c.weights[i]*x[i]
   const score=logit(z)
   if(score>=c.threshold/100)out.push({...b,score})
  }
  return out
 })
 for(const b of additions.sort((a,b)=>b.score-a.score))
  if(!kept.some(a=>iou(a,b)>=overlap))kept.push(b)
 return kept
}

function add(control,base,legacy,cfg){
 const out=control.slice()
 if(base.length>=cfg.peers){
  for(const b of legacy.slice().sort((x,y)=>y.score-x.score)){
   if(b.score< -cfg.margin/100)break
   if(base.some(a=>iou(a,b)>=cfg.overlap/100)||out.some(a=>iou(a,b)>=cfg.nms/100))continue
   const {x,y,w,h}=b
   out.push({x,y,w,h,score:-1/(1+Math.exp(b.score)),label:'person'})
  }
 }
 return out
}

// Run only scans made inevitable by the current detections. No raster or
// mutable WASM memory is shared across workers or held across an await.
function support(model,p,w,h,secondHeight,part){
 return model.accelerate(p,w,h,()=>{
  if(!rasterOf(p))return null
  const net=model.person,cfg=model.coverage.subarray(23),detail=cfg.subarray(42+695)
  const out={}
  if(part!==-2){
   // Split the two dense 32px passes without changing their vote order.
   if(secondHeight)out.normal=net.single(p,w,h,-1.7,secondHeight,phases[1],null)
   else out.border=borderView(net,p,w,h,cfg.subarray(14))
   if(w*h<=cfg[6]*10000)out.zoom=zoomView(net,p,w,h,cfg)
  }else out.wide=wideView(net,p,w,h,64,false,model.coverage)
  if(part!==-3&&w*h<=detail[24]*10000)out.detail=detailView(net,p,w,h,detail)
  return out
 })
}
async function prepare(model,p,w,h,minH,assist,start,observe){
 const net=model.person,cfg=model.coverage
 const memo={pyramids:new Map(),normal:{}}
 let task,first,second=0
 const key='wide'+Math.max(cfg[2]/1.125,minH)
 const ready=model.accelerate(p,w,h,()=>{
  if(!rasterOf(p)||minH>h||w*h>model.config[3]*10000)return false
  const views=memo.normal[minH]=runViews(net,net.normalViews(p,w,h,minH,null))
  const base=net.combine(views,h,-Infinity).filter(b=>b.score>=.7)
  // Coverage, voting and verification retain every protected primary.
  // A weak, empty or ambiguous scene waits for the original full pass.
  const certain=start&&base.some(b=>protectedBase(model,w,h,b))
  if(certain)start()
  // Coverage can add people but cannot remove these strong primaries.
  // Thus the zoom, detail and fine-network gates are already settled.
  if(!assist||!base.length||base.length<cfg[28]||!needsFine(model,base))return true
  const table=model.mix.table
  if(certain&&net.mix?.[0]===2&&table[0]===100&&table[1]===100&&!table[2]&&!table[4])second=table[3]
  task=(async()=>{try{return await assist(p,w,h,second)}catch{return null}})()
  const streams=scanPyramid(model.grids,p,w,h,model.config,net.net,observe)
  memo.pyramids.set(true,streams)
  if(!assist.wide)memo[key]=wideView(net,p,w,h,minH,false,cfg)
  if(second){
   first=net.single(p,w,h,-1.7,second,phases[0],null)
   memo.border=borderView(net,p,w,h,cfg.subarray(23+14))
  }
  return true
 })
 if(!ready)return null
 if(task){
  const result=await task
  if(result){
   if(second)memo.normal[second]=[first,result.normal]
   else memo.border=result.border
   if(result.wide)memo[key]=result.wide
   memo.zoom=result.zoom
   memo.detail=result.detail
  }
 }
 return memo
}

// Only share completed scans of this photo and this backend. A partial
// SIMD attempt may restart in JS, with a different set of candidates.
function run(model,p,w,h,dispatch,schedule){
 const c=model.mix,cache=new Map()
 let side=[],old=[]
 const jobs=new Map()
 function start(){
  for(const i of [4,3,2]){
   if(i===2&&!schedule?.third)break
   const [sx,sy,border,,flip]=c.table.slice((i-1)*5,i*5)
   if(sx===100&&sy===100&&!border&&!flip)continue
   // Attach the failure handler before doing further synchronous work.
   jobs.set(i,(async()=>{try{return await dispatch(i)}catch{return null}})())
  }
 }
 if(dispatch&&schedule){
  const extra=[]
  const observe=(a,W,H,s)=>extra.push(...project(c.head,a,W,H,s,c.ratio,c.limit))
  return prepare(model,p,w,h,64,schedule.assist,start,observe).then(memo=>{
   if(memo){
    cache.set(true,memo)
    if(memo.pyramids.has(true)){old=memo.pyramids.get(true)[1];side=extra}
   }
   return collect()
  })
 }
 return collect()
 function scan(minHeight){
  return model.accelerate(p,w,h,()=>{
   const simd=!!rasterOf(p)
   if(!cache.has(simd))cache.set(simd,{pyramids:new Map()})
   const memo=cache.get(simd),{pyramids}=memo
   function pyramid(fine){
    if(pyramids.has(fine))return pyramids.get(fine)
    const raw=[]
    const observe=minHeight===64?(a,W,H,s)=>{
     raw.push(...project(c.head,a,W,H,s,c.ratio,c.limit))
    }:null
    const streams=scanPyramid(model.grids,p,w,h,model.config,fine?model.person.net:null,observe)
    if(observe){side=raw;old=streams[1]}
    pyramids.set(fine,streams)
    return streams
   }
   return runViews(model.person,model.photoViews(p,w,h,-10,minHeight,true,true,false,pyramid,memo))
  })
 }
 function collect(){
  const original=scan(64),base=original.filter(b=>b.score>=.7)
  if(!base.length)return []
  const views=[original,[],[],[],[]]
  function finish(){
   const boxes=consensus(model,p,w,h,views,base)
   return add(boxes,base,views[5],c.recovery)
  }
  function evaluate(i){
   const [sx,sy,border,minHeight,flip]=c.table.slice((i-1)*5,i*5)
   views[i]=sx===100&&sy===100&&!border&&!flip?scan(minHeight):transformed(model,p,w,h,i)
  }
  if(dispatch&&!jobs.size)start()
  for(const i of [4,2,1])if(!jobs.has(i))evaluate(i)
  views.push(...model.accelerate(p,w,h,()=>[old,side].map(raw=>summarize(model,p,w,h,raw,base,c.cap))))
  if(!jobs.size){
   if(needsThird(views,base,c))evaluate(3)
   return finish()
  }
  return Promise.all(jobs.values()).then(results=>{
   let j=0
   for(const i of jobs.keys()){
    const boxes=results[j++]
    if(Array.isArray(boxes))views[i]=boxes
    else evaluate(i)
   }
   if(!jobs.has(3)&&needsThird(views,base,c))evaluate(3)
   return finish()
  })
 }
}
return {decode,run,transformed,support}
})()
