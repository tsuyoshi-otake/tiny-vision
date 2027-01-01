// A second view near the horizon uses the original weights on a 2x image.
// Each source pixel is sampled exactly once at an even grid coordinate.
function zoomView(net,...args){return runViews(net,zoomViewSteps(net,...args))}
function* zoomViewSteps(net,p,w,h,cfg){
 const [crop,s0,s1,s2,s3]=cfg
 const W=w*2,H=Math.floor(h*(crop/100))*2
 const a=resample(p,W,H,'warp_double',[],a=>{
  for(let y=0;y<H;y++){
   const row=(y>>1)*w,bottom=Math.min(h-1,(y>>1)+1)*w
   for(let x=0,i=y*W*4;x<W;x++,i+=4){
    const k=x>>1,l=Math.min(w-1,k+(x&1))
    const u=4*(row+k),v=4*(row+l),d=y&1?4*(bottom-row):0
    for(let c=0;c<3;c++)a[i+c]=(p[u+c]+p[v+c]+p[u+d+c]+p[v+d+c]+2)>>2
    a[i+3]=255
   }
  }
 })
 const raw=yield {p:a,w:W,h:H,phase:[1,.5,-.5],scales:[s0/10,s1/10,s2/10,s3/10]}
 const found=voteRank(net,raw,a,W,H,-2,true)
 dropView(a)
 return found.map(d=>({...d,x:d.x/2,y:d.y/2,w:d.w/2,h:d.h/2}))
}

function localSupport(box,others,overlap,floor){
 let best=floor
 for(const b of others)if(iou(box,b)>overlap/100)best=Math.max(best,b.score)
 return best
}

function zoomPeople(net,...args){return runViews(net,zoomPeopleSteps(net,...args))}
function* zoomPeopleSteps(net,p,w,h,normal,base,cfg,scans){
 const [minimum,area,height,dup,separate,overlap,peerGain,supportGain,cost]=cfg.subarray(5)
 if(base.length<minimum||w*h>area*10000)return []
 const candidates=yield* sharedView(scans?.memo,'zoom',zoomViewSteps(net,p,w,h,cfg))
 if(scans)scans.zoom=candidates
 const ranked=peers(candidates.map((b,i)=>({...b,index:i})).concat(base),1,0)
 const add=[]
 for(const {index,...b} of ranked){
  if(index===undefined||b.h>height||base.some(g=>iou(b,g)>dup/100))continue
  let peer=-2
  for(let j=0;j<candidates.length;j++)
   if(j!==index&&iou(b,candidates[j])<separate/100)peer=Math.max(peer,candidates[j].score)
  const support=localSupport(b,normal,overlap,-1)
  b.score+=peerGain/100*Math.min(3,peer)+supportGain/100*(support+1)-cost/100
  add.push(b)
 }
 return add
}

// Mirror the edge into a small margin so anchors can straddle the frame.
// Only return the visible intersection. The reflected pixels never enter
// the tracker, and duplicate reflections are suppressed below.
function borderView(net,...args){return runViews(net,borderViewSteps(net,...args))}
function* borderViewSteps(net,p,w,h,cfg){
 const [scale,side,top,bottom,anchor]=cfg,factor=scale/100
 const x0=Math.round(w*factor*side/100),y0=Math.round(h*factor*top/100)
 const W=2*x0+Math.round(w*factor),H=y0+Math.round(h*factor*(1+bottom/100))
 if(W<3||H<anchor)return []
 function idx(t,n){
  t=t<0?-t-1:t>=n?2*n-1-t:t
  return Math.min(n-1,Math.max(0,t))
 }
 const a=resample(p,W,H,'warp_border',[factor,x0,y0],a=>{
  const xs=new Uint32Array(W)
  for(let x=0;x<W;x++)xs[x]=idx(Math.floor((x-x0+.5)/factor),w)*4
  for(let y=0,i=0;y<H;y++){
   const row=idx(Math.floor((y-y0+.5)/factor),h)*w*4
   for(let x=0;x<W;x++,i+=4){
    const j=row+xs[x]
    a[i]=p[j];a[i+1]=p[j+1];a[i+2]=p[j+2];a[i+3]=255
   }
  }
 })
 const raw=yield {p:a,w:W,h:H,minH:anchor}
 const found=net.combine([voteRank(net,raw,a,W,H,-2.8,true)],H,-Infinity)
 dropView(a)
 return found.map(b=>({
  x:(b.x-x0)/factor,y:(b.y-y0)/factor,w:b.w/factor,h:b.h/factor,score:b.score,label:'person'
 }))
}

function borderPeople(net,...args){return runViews(net,borderPeopleSteps(net,...args))}
function* borderPeopleSteps(net,p,w,h,normal,wide,base,cfg,scans){
 const [minH,minW,visibleH,visibleW,dup,margin,support,gain,cut,isolated]=cfg.subarray(5)
 const add=[]
 const boxes=yield* sharedView(scans?.memo,'border',borderViewSteps(net,p,w,h,cfg))
 if(scans)scans.border=boxes
 for(const full of boxes){
  const b=clipPerson(full,w,h)
  if(b.h<minH||b.w<minW||b.h<full.h*visibleH/100||b.w<full.w*visibleW/100)continue
  if(Math.min(b.x,b.y,w-b.x-b.w,h-b.y-b.h)>margin||base.some(o=>iou(o,b)>dup/100))continue
  const evidence=localSupport(b,normal,support,-2)+localSupport(b,wide,support,-2)+localSupport(b,base,3,0)
  b.score+=gain/100*evidence+.7-cut/100-(base.length?0:isolated/100)
  add.push(b)
 }
 return add
}

// A second person must have its own observations at both grid offsets.
// Compare feet and spacing, allowing for a shorter companion. A separate
// rule checks partially obscured candidates against the wide view.
function companions(normal,wide,views,base,w,h,cfg){
 const [overlap,strong,ratio,feet,left,right,agreement,boost,minAgree,gain,bias,dup,support]=cfg
 const add=[]
 if(views.length!==2||!base.length)return add
 for(const b of normal){
  if(b.score>=.7||base.some(e=>iou(e,b)>dup/100))continue
  const agreementAt=level=>views.every(v=>v.some(e=>iou(e,b)>=level/100))
  if(!agreementAt(minAgree))continue
  const pair=base.some(d=>{
   if(d.score<strong/100||iou(b,d)>overlap/100)return false
   const z=Math.max(b.h,d.h),dx=Math.abs(b.x+b.w/2-d.x-d.w/2)/z
   return Math.min(b.h,d.h)>=ratio/100*z&&Math.abs(b.y+b.h-d.y-d.h)<feet/100*z&&dx>=left/100&&dx<right/100
  })
  const candidate=clipPerson(b,w,h)
  if(candidate.w<=0||candidate.h<=0)continue
  let score=b.score+gain/100*localSupport(b,wide,support,-2)+bias/100+.7
  if(pair&&agreementAt(agreement))score=Math.max(score,b.score+boost/100)
  if(score>=.7)add.push({...candidate,score})
 }
 return add
}

function contextPeople(net,...args){return runViews(net,contextPeopleSteps(net,...args))}
function* contextPeopleSteps(net,p,w,h,normal,wide,views,kept,cfg,onEmpty,onDetail,memo){
 const base=kept.filter(b=>b.score>=.7)
 const scans={zoom:[],border:[],memo}
 const extra=yield* zoomPeopleSteps(net,p,w,h,normal,base,cfg,scans)
 const border=extra.length
 extra.push(...yield* borderPeopleSteps(net,p,w,h,normal,wide,base,cfg.subarray(14),scans))
 const pair=extra.length
 extra.push(...companions(normal,wide,views,base,w,h,cfg.subarray(29)))
 const learned=cfg.subarray(42)
 if(learned.length)rankContext(extra,border,pair,normal,wide,views,base,p,w,h,learned.subarray(0,68))
 const accepted=[]
 for(const b of extra.sort((a,b)=>b.score-a.score)){
  if(b.score<.7||accepted.some(a=>iou(a,b)>cfg[8]/100))continue
  accepted.push(b)
 }
 if(learned.length){
  const ctx={p,w,h,normal,wide,views,base:base.concat(accepted).sort((a,b)=>b.score-a.score)}
  accepted.push(...yield* recoverPeopleSteps(net,ctx,scans,learned.subarray(68,695),learned.subarray(695),onEmpty,onDetail))
 }
 return kept.filter(b=>b.score>=.7||!accepted.some(a=>iou(a,b)>cfg[8]/100)).concat(accepted)
}
