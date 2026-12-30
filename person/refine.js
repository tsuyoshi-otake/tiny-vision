// Refine only the horizontal extent of each accepted detection.
// The mask and post head always see the original unpadded box.
function refineX(box,raw){
 let x=0,w=0,sum=0
 for(const b of raw){
   const overlap=iou(box,b)
   if(overlap<=.6)continue
   const v=overlap*Math.exp(2*b.score)
   x+=v*b.x;w+=v*b.w;sum+=v
 }
 if(sum===0)return box
 w/=sum
 return {...box,x:x/sum,w,pad:box.pad?w/32:0}
}
