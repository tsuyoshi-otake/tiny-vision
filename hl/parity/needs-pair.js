// Two unknown views. First settle all primary decisions. A new candidate
// still needs at least one known strong non-primary (possibly itself).
function needsPair(views,base,c,a,b){
 if(c.mask!==127||c.vote!==50||c.nms!==30||c.minimum!==100||
    c.protect!==100||c.align!==30)return true
 if(!Number.isInteger(a)||!Number.isInteger(b)||views.length!==7)return true
 for(let i=0;i<7;i++)if(!Array.isArray(views[i]))return true
 if(!(a>=1&&a<=4&&b>=1&&b<=4&&a!==b)||views[a].length||views[b].length)return true
 let kept=false
 for(const p of base){
  if(!(p.w>0&&p.h>0&&Number.isFinite(p.w*p.h)))return true
  if(p.h<c.minimum||p.score>=c.protect/50){kept=true;continue}
  let n=0
  for(let i=2;i<=5;i++)if(views[i].some(q=>q.w>0&&q.h>0&&iou(q,p)>=.5))n++
  if(n>=2)kept=true
  else if(n+2-(a===1||b===1?1:0)>=2)return true
 }
 if(!kept)return false
 for(let i=1;i<7;i++)for(const q of views[i]){
  if(q.score<.7||q.w<=0||q.h<=0)continue
  const Q=q.w*q.h
  // A candidate of area A must have IoU >= 1/2 with q, hence A >= Q/2,
  // and IoU < 3/10 with every primary p. By inclusion-exclusion,
  // |p intersect q| <= 2Q/3 + 3P/13 - 4A/39 <= 8Q/13 + 3P/13.
  if(!base.some(p=>{
   const P=p.w*p.h
   const z=Math.max(0,Math.min(p.x+p.w,q.x+q.w)-Math.max(p.x,q.x))*
           Math.max(0,Math.min(p.y+p.h,q.y+q.h)-Math.max(p.y,q.y))
   return z>(8*Q+3*P)/13+1e-7*(1+Q+P)
  }))return true
 }
 return false
}
