// Additional weak pair evidence from independent streams already available in photo mode.
function stream24(p,b,stream,skip){
 let best=0,u=0,vote=0,feet=0,head=0,mass=0,diff=0,high=-8
 for(const peak of stream){
  const q=peak.b||peak
  if(q===skip)continue
  const v=iou(p,q)
  if(!v)continue
  const delta=v-iou(b,q),prob=1/(1+Math.exp(-q.score)),g=Math.max(0,delta)*v
  const dy=(q.y+q.h-p.y-p.h)/p.h,dt=(p.y-q.y)/p.h
  const dx=(q.x+q.w*.5-p.x-p.w*.5)/p.w,s=prob*Math.exp(-4*dx*dx)
  if(v>u){u=v;best=v*q.score;diff=delta}
  mass+=g*prob
  if(delta>0){
   vote=Math.max(vote,g*prob)
   feet=Math.max(feet,s*Math.exp(-40*dy*dy))
   head=Math.max(head,s*Math.exp(-40*dt*dt))
   high=Math.max(high,q.score)
  }
 }
 return [u,best,diff,vote,Math.log1p(mass),feet,head,high]
}

function features24(p,b,u,n,w,h,tag,streams){
 const m=Math.max(p.h,b.h),r=Math.max(p.w,b.w)
 const dx=Math.abs(p.x+p.w*.5-b.x-b.w*.5)/r
 const top=(p.y-b.y)/m,foot=(p.y+p.h-b.y-b.h)/m
 const dh=Math.log(p.h/b.h),dw=Math.log(p.w/b.w)
 const edge=q=>Math.min(q.x,w-q.x-q.w)/q.w,vert=q=>Math.min(q.y,h-q.y-q.h)/q.h
 const area=u*(p.w*p.h+b.w*b.h)/(1+u)
 const out=[u,dx,top,foot,Math.abs(top),Math.abs(foot),dh,dw,Math.abs(dh),Math.abs(dw),
  Math.log(p.w/p.h),Math.log(b.w/b.h),Math.log(p.h/h),Math.log(p.h),Math.abs((p.x+p.w*.5)/w-.5),(p.y+p.h)/h,
  dx*Math.exp(-40*foot*foot),dx*Math.exp(-40*top*top),area/(p.w*p.h),area/(b.w*b.h),
  Math.min(edge(p),.4),Math.min(vert(p),.4),Math.min(edge(b),.4),Math.min(vert(b),.4),
  +(edge(p)<.02),+(vert(p)<.02),+(edge(b)<.02),+(vert(b)<.02),
  Math.log1p(n),p.score,b.score,p.score-b.score,+(tag===1),+(tag>=2)]
 for(const stream of streams)out.push(...stream24(p,b,stream,p))
 return out
}

// Called after verification. boxes includes the low-scoring original detector boxes.
// evidence has A, B, local A and (unused) fine. detail contains raw detail margins.
function overlap24(w,h,boxes,evidence,detail,kept,minimum,bytes){
 if(bytes.length!==85)throw Error('Invalid overlap classifier')
 const view=new DataView(bytes.buffer,bytes.byteOffset,85)
 const base=boxes.filter(b=>b.score>=.7),strong=kept.filter(b=>b.score>=.7)
 if(!base.length||!strong.length)return []
 const streams=[...evidence.slice(0,3),boxes.filter(b=>b.score<.7),detail]
 const cut=Math.log(bytes[82]/(100-bytes[82])),extra=[],found=[]
 for(const [i,tag] of [[0,0],[2,1],[1,2]])for(const {b:p} of evidence[i]){
  let u=0,b
  for(const q of base){
   const v=iou(p,q)
   if(v>u){u=v;b=q}
  }
  if(u<minimum||u>=bytes[83]/100)continue
  const x=features24(p,b,u,base.length,w,h,tag,streams)
  let sum=0
  for(let k=0;k<x.length;k++)sum+=x[k]*view.getInt8(k)
  const z=sum*view.getFloat32(74,true)+view.getFloat32(78,true)
  if(z<cut)continue
  let anchor,match=0
  for(const q of strong){
   const v=iou(b,q)
   if(v>match){match=v;anchor=q}
  }
  if(match<bytes[84]/100||strong.some(q=>q!==anchor&&iou(q,p)>=minimum))continue
  extra.push({p,z})
 }
 for(const {p,z} of extra.sort((a,b)=>b.z-a.z))
  if(!found.some(q=>iou(q,p)>=minimum))found.push({...p,score:.7+(z-cut)})
 return found
}
