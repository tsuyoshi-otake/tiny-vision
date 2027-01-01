// A possible extra person needs a retained neighbour, no overlap at 0.30
// with any primary, and two votes at 0.50 from distinct other streams.
// With one missing stream there must be two known witnesses, with two
// missing streams at least one. A known candidate counts as its own witness.
function needsLast(views,base,c,i){return needsViews(views,base,c,[i])}
function needsPair(views,base,c,i,j){return i===j||needsViews(views,base,c,[i,j])}

function needsViews(views,base,c,missing){
 if(c.mask!==127||c.vote!==50||c.nms!==30||c.minimum!==100||
    c.protect!==100||c.align!==30||views.length!==7)return true
 for(let i=0;i<7;i++)if(!Array.isArray(views[i]))return true
 for(const i of missing)if(!Number.isInteger(i)||i<1||i>4||views[i].length)return true
 const kept=[],unknown=missing.length-Number(missing.includes(1))
 for(const b of base){
  if(!(b.w>0&&b.h>0&&Number.isFinite(b.w*b.h)))return true
  if(b.h>=c.minimum&&b.score<c.protect/50){
   let votes=0
   for(let i=2;i<=5;i++)
    if(views[i].some(a=>a.w>0&&a.h>0&&iou(a,b)>=.5))votes++
   if(votes<2){
    if(votes+unknown>=2)return true
    continue
   }
  }
  kept.push(b)
 }
 if(!kept.length)return false
 const area=q=>q.w*q.h
 const intersection=(p,q)=>Math.max(0,Math.min(p.x+p.w,q.x+q.w)-Math.max(p.x,q.x))*
                            Math.max(0,Math.min(p.y+p.h,q.y+q.h)-Math.max(p.y,q.y))
 const voters=[]
 for(let i=1;i<7;i++)witness:for(const q of views[i]){
  if(q.score<.7||q.w<=0||q.h<=0)continue
  // For candidate area A and witness area Q, overlap is at least
  // (A+Q)/3. Hence intersection(p,q) <= 2Q/3 + 3P/13 - 4A/39.
  const Q=area(q)
  if(!(Q>0&&Number.isFinite(Q)))return true
  let max=2*Q
  for(const p of base){
   const P=area(p),offset=1e-7*(1+P+Q)
   // Every candidate contains a rectangle inside q of area I=(A+Q)/3.
   // Its x-overlap with p is bounded below by min(p.w, width-dx),
   // clipped to zero, where dx is the larger horizontal overhang of q.
   // The same holds in y. At fixed I the product of these positive
   // bounds is minimized by a full-width or full-height strip of q.
   // Indeed, with strip width z the unclipped product is
   // I+dx*dy-z*dy-I*dx/z (concave). Any part capped by p.w or p.h
   // is monotone towards an endpoint. The two strip bounds, less
   // 3(P+A)/13, are concave in A if we omit the zero floor. Test both
   // ends of [Q/2,2Q]. Only strict positives with a margin can prune.
   const dx=Math.max(0,p.x-q.x,q.x+q.w-p.x-p.w)
   const dy=Math.max(0,p.y-q.y,q.y+q.h-p.y-p.h)
   const x=Math.min(p.w,q.w-dx),y=Math.min(p.h,q.h-dy)
   if(x>0&&y>0&&x*y>(P+2*Q)*3/13+offset&&
      Math.min(x*Math.min(p.h,.5*q.h-dy),y*Math.min(p.w,.5*q.w-dx))>
       (P+.5*Q)*3/13+offset)continue witness
   max=Math.min(max,(2*Q/3+3*P/13-intersection(p,q)+1e-7*(1+Q+P))*39/4)
  }
  if(max<Q*.5)continue
  const v={q,i,max}
  if(missing.length===2){
   if(possible([v],Q*.5,max))return true
  }else for(const r of voters)if(r.i!==i){
   const R=area(r.q),low=Math.max(Q*.5,R*.5,Q+R-3*intersection(q,r.q))
   if(possible([v,r],low,Math.min(max,r.max)))return true
  }
  voters.push(v)
 }
 return false

 function possible(pair,minArea,maxArea){
  const eps=1e-7*(1+minArea+maxArea)
  if(minArea>maxArea+eps)return false
  let w0=0,w1=Infinity,h0=0,h1=Infinity
  for(const {q} of pair){
   w0=Math.max(w0,q.w/2);w1=Math.min(w1,q.w*2)
   h0=Math.max(h0,q.h/2);h1=Math.min(h1,q.h*2)
  }
  // Projecting a vote onto either axis gives IoU >= 1/2 there too.
  // Also p.h/H lies between .55 and 1.45 for some retained primary p.
  return kept.some(p=>check(p,w0,w1,Math.max(h0,p.h/1.45),Math.min(h1,p.h/.55),8))
  function check(p,u,U,v,V,depth){
   const e=1e-7*(1+U+V)
   if(u>U+e||v>V+e||u*v>maxArea+eps||U*V<minArea-eps)return false
   // Split the width/height ranges, retaining every ambiguous interval.
   // Neighbour alignment forces top <= p.y+.3H, bottom >= p.y+.7H.
   let l=Infinity,r=-Infinity,t=p.y+.3*V,b=p.y+.7*v
   for(const {q} of pair){
    // A vote requires intersection >= I and projected overlap of at
    // least one third of the sum of the two lengths on either axis.
    const I=(Math.max(u*v,minArea)+area(q))/3
    if(I>Math.min(U,q.w)*Math.min(V,q.h)+eps)return false
    const x=Math.max(I/Math.min(V,q.h),(u+q.w)/3)
    const y=Math.max(I/Math.min(U,q.w),(v+q.h)/3)
    l=Math.min(l,q.x+q.w-x);r=Math.max(r,q.x+x)
    t=Math.min(t,q.y+q.h-y);b=Math.max(b,q.y+y)
   }
   if(r-l>U+e||b-t>V+e)return false
   // The right and bottom edges are at least r,b. The left and top
   // edges are at most l,t. Lower-bound the overlap with each primary.
   for(const a of base){
    const x=Math.min(u,a.w,r-a.x,a.x+a.w-l)
    const y=Math.min(v,a.h,b-a.y,a.y+a.h-t)
    if(x>0&&y>0&&x*y>(Math.min(maxArea,U*V)+area(a))*3/13+eps)return false
   }
   if(!depth)return true
   const w=(u+U)/2,h=(v+V)/2
   if(U*v>V*u)return check(p,u,w,v,V,depth-1)||check(p,w,U,v,V,depth-1)
   return check(p,u,U,v,h,depth-1)||check(p,u,U,h,V,depth-1)
  }
 }
}
