// Rotate an anisotropic enlarged crop, then map box centres back to the
// original frame. Only the photo/paused path pays for this extra pass.
function detailView(net,...args){return runViews(net,detailViewSteps(net,...args))}
function* detailViewSteps(net,p,w,h,config){
 const sx=config[0]/100,sy=config[1]/100,angle=config[2]/1000
 const W=Math.floor(w*sx),H=Math.floor(h*sy*(config[3]/100)),sn=Math.sin(angle),cs=Math.cos(angle)
 const a=resample(p,W,H,'warp_detail',[sx,sy,sn,cs],a=>{
  for(let y=0,i=0;y<H;y++)for(let x=0;x<W;x++,i+=4){
   const u=(x+.5-W/2)/sx,v=(y+.5-H/2)/sy
   const px=Math.max(0,Math.min(w-1,w/2+cs*u+sn*v-.5)),py=Math.max(0,Math.min(h-1,H/(2*sy)-sn*u+cs*v-.5))
   const l=px|0,t=py|0,r=Math.min(w-1,l+1),d=Math.min(h-1,t+1)
   const fx=px-l,fy=py-t
   for(let c=0;c<3;c++){
    const v=(1-fy)*((1-fx)*p[4*(t*w+l)+c]+fx*p[4*(t*w+r)+c])+fy*((1-fx)*p[4*(d*w+l)+c]+fx*p[4*(d*w+r)+c])
    a[i+c]=Math.round(v)
   }
   a[i+3]=255
  }
 })
 const scales=Array.from({length:6},(_,i)=>(config[4+i]+256*config[10+i])/20)
 const raw=yield {p:a,w:W,h:H,scales}
 const found=voteRank(net,raw,a,W,H,-config[16]/100,true)
 dropView(a)
 return found.map(b=>{
  const u=(b.x+b.w/2-W/2)/sx,v=(b.y+b.h/2-H/2)/sy
  return {x:w/2+cs*u+sn*v-b.w/(2*sx),y:H/(2*sy)-sn*u+cs*v-b.h/(2*sy),w:b.w/sx,h:b.h/sy,score:b.score,label:'person'}
 })
}

function detailFeatures(p,w,h,b,kind,context){
 const {normal,wide,views,base}=context
 const x=extraFeatures(b,kind,normal,wide,views,base,p,w,h)
 x.push(+(kind===2),+(kind===3),+(kind===4))
 return x.concat(...patchDescriptor(p,w,h,b))
}

// Signed 8-bit weights. Geometry, orientations and colour contrasts have
// different ranges, so each block has its own floating-point scale.
function detailScore(X,weights){
 const d=new DataView(weights.buffer,weights.byteOffset,weights.byteLength)
 let z=d.getFloat32(623,true),i=0
 for(const [end,at] of [[51,611],[499,615],[611,619]]){
  let dot=0
  for(;i<end;i++)dot+=d.getInt8(i)*X[i]
  z+=dot*d.getFloat32(at,true)
 }
 return z
}

function detailSamples(ctx,scans,config,visit,normalOnly=false){
 const {p,w,h,normal,wide,base}=ctx
 const sources=normalOnly?[[],normal]:[scans.detail,normal,wide,scans.border,scans.zoom]
 for(let k=0;k<sources.length;k++)for(const box of sources[k]){
  const b=clipPerson(box,w,h)
  if(b.w<config[17]||b.h<config[18]||b.h<box.h*(config[19]/100)||b.w<box.w*(config[20]/100))continue
  if((k>0&&box.score< -config[21]/100)||base.some(e=>iou(b,e)>config[22]/100))continue
  visit(b,detailFeatures(p,w,h,b,k,ctx))
 }
}

function recoverPeople(net,...args){return runViews(net,recoverPeopleSteps(net,...args))}
function* recoverPeopleSteps(net,ctx,scans,weights,config,onEmpty,onDetail){
 const {p,w,h,base}=ctx
 if(w*h>config[24]*10000)return []
 if(!base.length){
  // Reuse the normal boxes, geometry and classifier without another grid pass.
  if(onEmpty)detailSamples(ctx,scans,config,(b,X)=>onEmpty(b,detailScore(X,weights)+config[23]/100),true)
  return []
 }
 scans.detail=yield* sharedView(scans.memo,'detail',detailViewSteps(net,p,w,h,config))
 const candidates=[],found=[]
 detailSamples(ctx,scans,config,(b,X)=>{
  const z=detailScore(X,weights)+config[23]/100
  if(onDetail)onDetail(b,z)
  if(z>=0)candidates.push({...b,score:.7+z})
 })
 for(const b of candidates.sort((a,b)=>b.score-a.score))
  if(!found.some(e=>iou(e,b)>config[22]/100))found.push(b)
 return found
}
