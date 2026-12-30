// Use in the scope of cluster(), iou(), appearance() and contourEvidence().
// v7 single() can call: return voteRank(this,raw,p,w,h,limit)
// No weight changes. A slow and a fast option share the same geometry.
function voteRank(net,raw,p,W,H,limit=.7,fast=false) {
 const head=net.head,mask=net.mask,sorted=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const scored=[]
 for(let d of cluster(sorted,W,H)){
   let q=0
   for(const shift of fast?[0]:[0,.03,-.03]){
     const b={...d,y:d.y+d.h*shift,cy:d.cy+d.h*shift,xf:d.xf.slice()}
     q+=head.score(p,W,H,b,head.predict(appearance(b,p,W,H)))
   }
   q/=fast?1:3
   const extra=.5*(Math.max(0,.4-d.cy/H)+Math.max(0,.3-d.h/H))
   let score=q+.7-head.threshold+extra
   if(score<limit-.5)continue
   const e=contourEvidence(mask,p,W,H,d)
   score+=Math.max(-.5,Math.min(.5,net.strength*Math.log(Math.max(1e-10,e)/72)))
   if(score<limit)continue
   let x=0,y=0,w=0,h=0,sum=0
   for(let b of sorted){
     const ov=iou(d,b)
     if(ov<=.6)continue
     const weight=ov*Math.exp(2*b.score)
     x+=weight*b.x;y+=weight*b.y;w+=weight*b.w;h+=weight*b.h;sum+=weight
   }
   if(sum>0){x/=sum;y/=sum;w/=sum;h/=sum}
   else{x=d.x;y=d.y;w=d.w;h=d.h}
   const pad=d.xf[65]<Math.LN2?w/32:0
   scored.push({x:x-pad,y:y-.025*h,w:w+2*pad,h:h*1.03,score,label:'person'})
 }
 const keep=[]
 for(const d of scored.sort((a,b)=>b.score-a.score)){
   let cost=0
   for(const e of keep)cost+=Math.max(0,(iou(e,d)-.15)*5)
   const score=d.score-.5*Math.min(1,cost)
   if(score>=limit)keep.push({...d,score})
 }
 return keep.sort((a,b)=>b.score-a.score)
}
