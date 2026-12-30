// Mean absolute unsmoothed logit in the uncertain part of the learned shape
// prior. Evaluate just these pixels with the existing mask weights.
function contourEvidence(mask,rgba,w,h,box) {
 const p=new Uint8Array(8192)
 for(let i=0;i<2048;i++){
   const x=Math.max(0,Math.min(w-1,Math.floor(box.x+(i%32+.5)*box.w/32)))
   const y=Math.max(0,Math.min(h-1,Math.floor(box.y+((i>>5)+.5)*box.h/64)))
   const j=(y*w+x)*4
   p[i*4]=rgba[j];p[i*4+1]=rgba[j+1];p[i*4+2]=rgba[j+2]
 }
 const X=mask.scoreFeatures(p,true)
 let count=0,sum=0
 for(let i=0;i<2048;i++){
   if(Math.abs(mask.P[i])>=1)continue
   count++;sum+=Math.abs(mask.logit(X,i))
 }
 return sum/count
}
function contourRank(mask,rgba,w,h,candidates,limit=.7,strength=.8,raw){
 const out=[]
 for(const b of candidates){
   if(b.score<limit-.5)continue
   const evidence=contourEvidence(mask,rgba,w,h,b)
   const score=b.score+Math.max(-.5,Math.min(.5,strength*Math.log(Math.max(1e-10,evidence)/72)))
   if(score>=limit){
     const {pad,...a}=raw?refineX(b,raw):b
     out.push({...a,x:a.x-pad,w:a.w+2*pad,score})
   }
 }
 return out.sort((a,b)=>b.score-a.score)
}
