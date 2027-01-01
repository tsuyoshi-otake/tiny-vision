// Exactly one unfinished view, represented by an empty array. The other
// six streams and the original strong boxes must already be final.
function needsLast(views,base,c,missing){
 if(c.mask!==127||c.vote!==50||c.nms!==30||c.minimum!==100||
    c.protect!==100||c.align!==30)return true
 if(!Number.isInteger(missing)||missing<1||missing>4||views.length!==7||
    views[missing]?.length!==0)return true
 for(let i=0;i<7;i++)if(!Array.isArray(views[i]))return true
 let kept=false
 for(const b of base){
  if(!(b.w>0&&b.h>0&&Number.isFinite(b.w*b.h)))return true
  if(b.h<c.minimum||b.score>=c.protect/50){kept=true;continue}
  // Primary support uses views 2 through 5, including weak detections.
  let votes=0
  for(let i=2;i<=5;i++)
   if(views[i].some(a=>a.w>0&&a.h>0&&iou(a,b)>=.5))votes++
  if(votes===1&&missing!==1)return true
  if(votes>=2)kept=true
 }
 // Every addition needs a retained primary. Legacy recovery uses stream
 // 5 and the original base, neither of which changes with views 1 to 4.
 if(!kept)return false
 // Primary decisions are settled. Disable only that part of needsThird.
 // Its area test treats every pair of non-primary streams symmetrically.
 // A new candidate needs two known votes. A known candidate can count
 // itself as one of those two. An original primary would suppress it.
 return needsThird(views,base,{...c,minimum:Infinity})
}
