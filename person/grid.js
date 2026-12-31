function iou(a,b){
 const z=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y))
 return z/(a.w*a.h+b.w*b.h-z||1)
}
function integral(p,w,h){
 const f=new Float32Array((w+1)*(h+1))
 for(let y=0,i=0;y<h;y++){
  let s=0
  for(let x=1,k=y*(w+1)+1;x<=w;x++,k++,i+=4){
   s+=(p[i]+p[i+1]*2+p[i+2])*.25
   f[k+w+1]=s+f[k]
  }
 }
 return f
}
// Columns and rows of a level. Smaller levels cannot hold one receptive field.
function gridSize(w,h,s,rows=0){return [Math.ceil(w/s)+6,rows||Math.ceil(h/s)+4]}
function usable([U,V]){return U>=9&&V>=15}
function layer(f,w,h,s,p,ox=0,oy=0,uc,vc,gpu=false){
 const [u,v]=gridSize(w,h,s),U=uc||u,V=vc||v,W=U*5,H=V*5
 const g=new Float32Array(W*H)
 const r=(z,max)=>Math.max(0,Math.min(max-1,Math.round(z)))
 const X=new Int32Array(2*W)
 for(let x=0;x<W;x++){
  X[x*2]=r((x/5-3+ox)*s,w)
  X[x*2+1]=Math.max(X[x*2]+1,r(((x+1)/5-3+ox)*s,w))
 }
 for(let y=0;y<H;y++){
  const b=r((y/5-2+oy)*s,h),d=Math.max(b+1,r(((y+1)/5-2+oy)*s,h)),m=b*(w+1),n=d*(w+1)
  for(let x=0;x<W;x++){
   const u=X[2*x],v=X[2*x+1]
   g[y*W+x]=(f[n+v]-f[n+u]-f[m+v]+f[m+u])/((d-b)*(v-u))
  }
 }
 const m=new Uint8Array(U*V*15)
 const norm=gpu?null:histogramGrid(g,U,V,m)
 // Additional channels preserve edges, luminance, chroma and image position.
 const clip=x=>Math.min(255,Math.max(0,Math.round(x)))
 const scale=clip(175+52*Math.log2(12*s/h))
 for(let x=0;x<U;x++){
  const px=(x-2.5+ox)*s
  X[2*x]=r(px,w)
  X[2*x+1]=clip(350*Math.abs(px/w-.5))
 }
 for(let y=0,i=0;y<V;y++){
  const py=(y-1.5+oy)*s,row=r(py,h)*w,pos=clip(64+128*py/h)
  for(let x=0;x<U;x++,i++){
   const k=i*15
   if(norm)m[k+8]=clip(34*Math.log1p(Math.sqrt(norm[i])/8))
   const t=y*5*W+x*5+2*W+2
   let l=0
   for(let j=-1;j<=1;j++)for(let h=-1;h<=1;h++)l+=g[t+W*j*2+h*2]
   m[k+9]=clip(l/9)
   const p0=4*(row+X[2*x])
   m[k+10]=clip(128+(p[p0]-p[p0+2])*1.4)
   m[k+11]=clip(128+(2*p[p0+1]-p[p0]-p[p0+2])*1.2)
   m[k+12]=scale
   m[k+13]=pos
   m[k+14]=X[2*x+1]
  }
 }
 return gpu?{U,V,m,s,g}:{U,V,m,s}
}
function histogramGrid(g,U,V,m){
 const W=U*5,H=V*5,a=new Float32Array(U*V*8)
 for(let y=2;y<H-3;y++){
  const row=(y-2)/5,yy=row|0,fy=row-yy
  for(let x=2;x<W-3;x++){
   const k=y*W+x,dx=g[k+1]-g[k-1],dy=g[k+W]-g[k-W]
   const l=Math.sqrt(dx*dx+dy*dy)
   if(l<1)continue
   const angle=Math.atan2(dy,dx)*(8/Math.PI)+8
   const b=angle|0,j0=b&7,j1=(b+1)&7,t=angle-b
   const col=(x-2)/5,xx=col|0,fx=col-xx
   const e=(yy*U+xx)*8,q=e+U*8
   const left=l*(1-fx),right=l*fx
   const tl=left*(1-fy),tr=right*(1-fy),bl=left*fy,br=right*fy
   a[e+j0]+=tl*(1-t);a[e+j1]+=tl*t
   a[e+8+j0]+=tr*(1-t);a[e+8+j1]+=tr*t
   a[q+j0]+=bl*(1-t);a[q+j1]+=bl*t
   a[q+8+j0]+=br*(1-t);a[q+8+j1]+=br*t
  }
 }
 const norm=new Float32Array(U*V),blk=new Float32Array(U*V)
 for(let i=0;i<a.length;i++)norm[i>>3]+=a[i]*a[i]
 for(let y=0;y<V-1;y++)for(let x=0;x<U-1;x++){
  let i=y*U+x
  blk[i]=1/Math.sqrt(2000+norm[i]+norm[i+1]+norm[i+U]+norm[i+U+1])
 }
 for(let i=U+1;i<U*(V-1)-1;i++){
  const b0=blk[i],b1=blk[i-1],b2=blk[i-U],b3=blk[i-U-1]
  for(let j=0;j<8;j++){
   const u=a[i*8+j]
   m[i*15+j]=Math.round(127*(Math.min(.25,u*b0)+Math.min(.25,u*b1)+Math.min(.25,u*b2)+Math.min(.25,u*b3)))
  }
 }
 return norm
}
