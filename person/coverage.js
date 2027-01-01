// Reuse the same CNN and patch head at a different aspect ratio. Replicate
// the last row to allow anchors to extend below a cropped torso.
function wideView(net,...args){return runViews(net,wideViewSteps(net,...args))}
function* wideViewSteps(net,p,w,h,minH,fast,settings){
 const [width,padding,minAnchor]=settings
 const W=Math.round(w*(width/100)),H=Math.floor(h*(1+padding/100))
 const start=Math.max(minAnchor/1.125,minH)
 if(W<3||start*1.125/12>=H/9.6)return []
 const a=resample(p,W,H,'warp_wide',[],a=>{
  const xs=new Int32Array(W),frac=new Float64Array(W)
  for(let x=0;x<W;x++){
   const t=(x+.5)*w/W-.5
   xs[x]=t|0;frac[x]=t-xs[x]
  }
  for(let y=0,i=0;y<h;y++)for(let x=0;x<W;x++,i+=4){
   const j=(y*w+xs[x])*4,u=frac[x]
   for(let c=0;c<3;c++)a[i+c]=p[j+c]+(p[j+c+4]-p[j+c])*u+.5
   a[i+3]=255
  }
  for(let y=h;y<H;y++)a.copyWithin(4*W*y,4*W*(h-1),4*W*h)
 })
 const raw=yield {p:a,w:W,h:H,minH:start}
 const candidates=net.combine([voteRank(net,raw,a,W,H,-1.7,fast)],H,-Infinity)
 dropView(a)
 return candidates.map(e=>clipPerson(e,w,h,W/w)).filter(b=>b.h>0&&b.w>0)
}

function clipPerson(e,w,h,scale=1,pad=0){
 const x=Math.max(0,(e.x-pad)/scale),y=Math.max(0,e.y)
 return {...e,x,y,w:Math.min(w,(e.x+e.w+pad)/scale)-x,h:Math.min(h,e.y+e.h)-y}
}

// When a scene already has people, use a denser grid near the horizon.
// Cap the work on large inputs and reuse the luminance integral.
function farView(net,...args){return runViews(net,farViewSteps(net,...args))}
function* farViewSteps(net,p,w,h,base,f,settings,memo){
 if(!base.length)return []
 const [crop,areaLimit,areaRef,s1,s2,s3,maxScale,maxH,overlap,cut,center]=settings
 const area=w*h,scales=area<=areaLimit*10000?[s1/10,s2/10]:[s3/10*Math.max(1,Math.sqrt(area/(areaRef*10000)))]
 let small=memo?.far
 if(!small){
  const raw=yield {p,w,h,f,scales:scales.filter(s=>s<maxScale/10),rows:h*(crop/100)}
  small=voteRank(net,raw,p,w,h,-2,true)
  if(memo)memo.far=small
 }
 const ranked=peers(small.map(d=>({...d,far:true})).concat(base),1,0)
 const extra=[]
 for(const {far,...d} of ranked){
  if(!far||d.h>maxH||base.some(b=>iou(b,d)>=overlap/100))continue
  d.score-=cut/100+Math.abs((d.y+d.h*.5)/h-center/100)
  extra.push(d)
 }
 return extra
}

// Only the underlying candidates are shared between two minimum heights.
// The normal detections, eligibility checks and support scores can change.
function* sharedView(memo,key,steps){
 if(!memo)return yield* steps
 return memo[key]??=(yield* steps)
}

function coverage(net,...args){return runViews(net,coverageSteps(net,...args))}
function* coverageSteps(net,p,w,h,normal,minH,fast,f,settings,views=[],onEmpty,onDetail,memo){
 const start=Math.max(settings[2]/1.125,minH)
 const wide=yield* sharedView(memo,'wide'+start,wideViewSteps(net,p,w,h,minH,fast,settings))
 const [rel,overlap,weight,cut,boost,pivot,penalty,weakCut,pad]=settings.subarray(3)
 // Use a fixed reference for cross-view support and suppression. Moving
 // the display threshold should only remove or restore the same boxes.
 const base=normal.filter(b=>b.score>=.7),extra=[]
 function rescore(b,other,gain,bias,cost){
  let support=-2
  for(const e of other)if(iou(b,e)>overlap/100)support=Math.max(support,e.score)
  return b.score+gain/100*support+boost/100*(b.h/h-pivot/100)+.7-bias/100-(base.length?0:cost/100)
 }
 for(const b of wide)if(b.h>=h*rel/100)
  extra.push({...b,score:rescore(b,normal,weight,cut,penalty)})
 for(const b of normal){
  if(b.score>=.7)continue
  const c=clipPerson(b,w,h)
  if(c.h<h*rel/100||c.w<=0)continue
  const score=rescore(c,wide,overlap,weakCut,penalty/2)
  if(score>b.score)extra.push({...clipPerson(c,w,h,1,c.w*pad/100),score})
 }
 if(minH<=64)extra.push(...yield* farViewSteps(net,p,w,h,base,f,settings.subarray(12),memo))
 let kept=base.slice()
 for(const b of extra.sort((a,b)=>b.score-a.score))
  if(!kept.some(e=>iou(b,e)>overlap/100)&&!normal.some(e=>e.score>b.score&&iou(b,e)>overlap/100))kept.push(b)
 if(!fast&&minH<=64&&settings.length>23)kept=yield* contextPeopleSteps(net,p,w,h,normal,wide,views,kept,settings.subarray(23),onEmpty,onDetail,memo)
 // Retain original weak hypotheses at lower thresholds unless replaced.
 const additions=kept.slice(base.length)
 for(const b of normal)if(b.score<.7&&!additions.some(e=>e.score>=b.score&&iou(b,e)>overlap/100))kept.push(b)
 return kept.sort((a,b)=>b.score-a.score)
}
