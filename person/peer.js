// Soft geometric support from other nearby detections of comparable apparent size.
function peers(boxes,gain,scale){
 const a=boxes.map(d=>{
   const x=d.x+d.w*.5,y=d.y+d.h*.5
   let best=0
   for(let e of boxes){
    if(d===e||e.score<0||iou(d,e)>.15)continue
    let z=Math.max(e.h,d.h)
    const dx=(x-e.x-e.w*.5)/z,dy=(y-e.y-e.h*.5)/z,r=Math.log(d.h/e.h)
    const affinity=Math.exp(-.3*dx*dx-8*dy*dy-3*r*r)
    const q=affinity/(1+Math.exp(1.5-1.5*e.score))
    best=Math.max(best,q)
   }
   return {...d,score:d.score+gain*best+scale*Math.min(1,Math.max(-1,Math.log(160/d.h)))}
 })
 return a.sort((a,b)=>b.score-a.score)
}
