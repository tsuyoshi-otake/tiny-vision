// Joint geometry and cross-view evidence for additional context boxes.
function extraFeatures(b,kind,normal,wide,views,base,p,W,H){
 const x=b.x+b.w/2,y=b.y+b.h/2,r=b.w/b.h
 const edge=Math.min(b.x,W-b.x-b.w)/b.w,hor=Math.min(b.y,H-b.y-b.h)/b.h
 const out=[+(kind===0),+(kind===1),b.score,Math.min(0,b.score-.7),
   Math.log(b.h/H),Math.log(b.h/128),Math.log(r/.37),Math.abs(Math.log(r/.37)),
   Math.abs(x/W-.5),y/H,Math.abs(y/H-.45),Math.min(.4,edge),Math.min(.4,hor),
   +(edge<.02),+(hor<.02),Math.log1p(base.length)]
 let cov=0,overlap=0,near=0,feet=0,heads=0,smaller=0,strong=0,contact=0
 for(const e of base){
  const z=Math.max(b.h,e.h),dx=Math.abs(x-e.x-e.w/2)/z
  const dy=(y-e.y-e.h/2)/z,dh=(b.h-e.h)/z
  const u=iou(b,e),inter=u*(b.w*b.h+e.w*e.h)/(1+u)
  cov=Math.max(cov,inter/(b.w*b.h));overlap=Math.max(overlap,u)
  const a=Math.exp(-.5*dx*dx-4*dh*dh)
  near=Math.max(near,a*Math.exp(-12*dy*dy))
  feet=Math.max(feet,a*Math.exp(-40*(dy+.5*dh)**2))
  heads=Math.max(heads,a*Math.exp(-40*(dy-.5*dh)**2))
  smaller+=e.h<=b.h*1.5
  if(u>.03)contact=Math.max(contact,e.score)
  strong=Math.max(strong,e.score)
 }
 out.push(cov,overlap,near,feet,heads,Math.log1p(smaller),Math.min(5,strong),Math.min(5,contact))
 const support=boxes=>{
  let best=0,score=-2
  for(const e of boxes){
   const u=iou(b,e)
   if(u>best){best=u;score=e.score}
  }
  return [best,score*best]
 }
 const [a,s]=support(views[0]),[c,t]=support(views[1])
 out.push(...support(normal),...support(wide),Math.min(a,c),Math.max(a,c),Math.min(s,t),Math.max(s,t))
 // Small local luminance/gradient measurements divided by the patch contrast.
 const D=new Float32Array(14*20)
 for(let j=0,k=0;j<20;j++)for(let i=0;i<14;i++){
  const u=Math.max(0,Math.min(W-1,Math.floor(x+(i-6.5)*b.w/10)))
  const v=Math.max(0,Math.min(H-1,Math.floor(y+(j-9.5)*b.h/16)))
  const l=4*(v*W+u)
  D[k++]=(p[l]+p[l+1]*2+p[l+2])*.25
 }
 const dist=(i,j)=>Math.abs(D[i]-D[j])
 for(let k=0;k<4;k++){
  let edge=0,inner=0,sym=0,vert=0
  for(let j=2+4*k;j<6+4*k;j++){
   const q=j*14
   for(let i=2;i<=6;i++){
    sym+=dist(q+i,q+13-i)
    inner+=dist(q+i,q+i+1)+dist(q+13-i,q+12-i)
    vert+=dist(q+i,q+i+14)+dist(q+13-i,q+27-i)
   }
   edge+=dist(q+1,q+5)+dist(q+8,q+12)
  }
  const norm=200+inner+vert
  out.push(edge/norm,sym/norm,vert/norm,Math.log(norm/1000))
 }
 return out
}
// 48 signed int8 coefficients, scale, 3 intercepts, and blending factor.
function contextScore(features,kind,bytes){
 const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
 let sum=0
 for(let i=0;i<48;i++)sum+=d.getInt8(i)*features[i]
 const z=sum*d.getFloat32(48,true)+d.getFloat32(52+4*kind,true)
 return features[2]+d.getFloat32(64,true)*(.7+z-features[2])
}

function rankContext(extra,border,pair,normal,wide,views,base,p,w,h,bytes){
 for(let i=border;i<extra.length;i++){
  const b=extra[i],kind=i<pair?1:2
  b.score=contextScore(extraFeatures(b,kind,normal,wide,views,base,p,w,h),kind,bytes)
 }
}
