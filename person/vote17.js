// Apply after mergeScale, only to members of the original >=.7 base set.
// pyramids contains both unfiltered arrays returned by scalePeaks.
function voteSize(b,pyramids,w,h,overlap,code){
 let dw=0,dh=0
 for(const peaks of pyramids){
  let best,u=0
  for(const {b:p} of peaks){
   const v=iou(b,p)
   if(v>u){best=p;u=v}
  }
  if(u>=overlap){
   dw+=Math.log(best.w/b.w)
   dh+=Math.log(best.h/b.h)
  }
 }
 // code/128 is the total vote. A missing branch contributes zero change.
 const width=b.w*Math.exp(code*dw/256),height=b.h*Math.exp(code*dh/256)
 return clipPerson({...b,x:b.x+(b.w-width)/2,y:b.y+(b.h-height)/2,w:width,h:height},w,h)
}
