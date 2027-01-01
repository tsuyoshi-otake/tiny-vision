// Extract features on original base boxes, before voteSize. Pyramids in
// order: A, B (including wide), local A, and fine (empty when disabled).
function baseEvidence(model,p,w,h,b,base,pyramids){
 const others=base.filter(a=>a!==b)
 const d=detailFeatures(p,w,h,b,1,{normal:[],wide:[],views:[[],[]],base:others})
 const x=[headLikelihood(p,w,h,b,model.headWeights),detailScore(d,model.coverage.subarray(133)),
  model.person.head.score(p,w,h,b,0),...d.slice(0,24),...d.slice(32,48)]
 const top=Array(6).fill(0),sum=top.slice()
 for(const a of others){
  const dx=(a.x+a.w/2-b.x-b.w/2)/b.h,dy=(a.y+a.h/2-b.y-b.h/2)/b.h
  const dh=Math.log(a.h/b.h),v=Math.exp(-.5*dx*dx-12*dy*dy-4*dh*dh)
  const f=[v,v*Math.min(4,a.score),Math.exp(-.1*dx*dx-20*dy*dy-12*dh*dh),
   iou(a,b),+(a.score>b.score),+(a.h>b.h)]
  for(let i=0;i<6;i++){top[i]=Math.max(top[i],f[i]);sum[i]+=f[i]}
 }
 x.push(...top,...sum)
 const desc=[]
 for(const peaks of pyramids){
  let u=0,best
  for(const q of peaks){
   const v=iou(q.b,b)
   if(v>u){u=v;best=q}
  }
  const a=best?best.b:b,l=Math.log(a.h/b.h),m=Math.log(a.w/b.w)
  const dx=Math.abs(a.x+a.w/2-b.x-b.w/2)/b.w,dy=Math.abs(a.y+a.h/2-b.y-b.h/2)/b.h
  x.push(u,u*a.score,u*l,u*Math.abs(l),u*m,u*Math.abs(m),u*dx,u*dy)
  if(desc.length<2)desc.push(best?best.x.slice(40,64).map(v=>v*u):Array(24).fill(0))
 }
 const [a,c]=desc
 for(let j=0;j<24;j++)x.push((a[j]+c[j])/2)
 for(let j=0;j<24;j++)x.push(Math.abs(a[j]-c[j]))
 return x
}
function protectedBase(model,w,h,b){
 const [large,,edge,score]=model.guard
 return b.score>=score/100||b.h>=large/100*h||
    Math.min(b.x,w-b.x-b.w)<edge/100*b.w||Math.min(b.y,h-b.y-b.h)<edge/100*b.h
}
function keepBase(model,p,w,h,b,base,pyramids,support=false){
 const [,standard,,,small,margin,protectedCutoff]=model.guard
 if((support&&b.h<small)||protectedBase(model,w,h,b))return true
 const x=baseEvidence(model,p,w,h,b,base,pyramids)
 // Preserve detections supported by the head or by B and local A.
 const supported=x[0]>=model.config[6]/100||(x[64]+x[72])/2>=-margin/100
 if(support&&supported)return true
 // For uncorroborated boxes use the same cutoff as the extra check
 // for small figures. The original protections above still apply.
 const cutoff=support?protectedCutoff:b.h>=small&&!supported?model.scene[1]:standard
 const view=model.verifier
 let sum=0
 for(let i=0;i<135;i++)sum+=view.getInt8(i)*x[i]
 return sum*view.getFloat32(135,true)+view.getFloat32(139,true)>=Math.log(cutoff/(100-cutoff))
}
