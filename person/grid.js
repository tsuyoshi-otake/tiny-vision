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
function layer(f,w,h,s,p,ox=0,oy=0,uc,vc){
 const U=uc||Math.ceil(w/s)+6,V=vc||Math.ceil(h/s)+4,W=U*5,H=V*5
 const g=new Float32Array(W*H),a=new Float32Array(U*V*8)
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
 for(let y=2;y<H-3;y++)for(let x=2;x<W-3;x++){
  const k=y*W+x,dx=g[k+1]-g[k-1],dy=g[k+W]-g[k-W]
  const l=Math.sqrt(dx*dx+dy*dy)
  if(l<1)continue
  const angle=Math.atan2(dy,dx)*(8/Math.PI)+8
  const b=angle|0,j0=b&7,j1=(b+1)&7,t=angle-b
  const col=(x-2)/5,row=(y-2)/5,xx=col|0,yy=row|0,fx=col-xx,fy=row-yy
  for(let m=0;m<2;m++)for(let n=0;n<2;n++){
   const e=((yy+m)*U+xx+n)*8,c=l*(n?fx:1-fx)*(m?fy:1-fy)
   a[e+j0]+=c*(1-t);a[e+j1]+=c*t
  }
 }
 const norm=new Float32Array(U*V),blk=new Float32Array(U*V)
 for(let i=0;i<a.length;i++)norm[i>>3]+=a[i]*a[i]
 for(let y=0;y<V-1;y++)for(let x=0;x<U-1;x++){
  let i=y*U+x
  blk[i]=1/Math.sqrt(2000+norm[i]+norm[i+1]+norm[i+U]+norm[i+U+1])
 }
 const z=new Uint8Array(a.length)
 for(let i=U+1;i<U*(V-1)-1;i++)for(let k=i*8;k<i*8+8;k++){
  const u=a[k]
  z[k]=Math.round(127*(Math.min(.25,u*blk[i])+Math.min(.25,u*blk[i-1])+Math.min(.25,u*blk[i-U])+Math.min(.25,u*blk[i-U-1])))
 }
 // Additional channels preserve edges, luminance, chroma and image position.
 const m=new Uint8Array(U*V*15)
 const clip=x=>Math.min(255,Math.max(0,Math.round(x)))
 for(let y=0,i=0;y<V;y++)for(let x=0;x<U;x++,i++){
  const k=i*15
  for(let j=0;j<8;j++)m[k+j]=z[8*i+j]
  m[k+8]=clip(34*Math.log1p(Math.sqrt(norm[i])/8))
  const px=(x-2.5+ox)*s,py=(y-1.5+oy)*s
  const t=y*5*W+x*5+2*W+2
  let l=0
  for(let j=-1;j<=1;j++)for(let h=-1;h<=1;h++)l+=g[t+W*j*2+h*2]
  m[k+9]=clip(l/9)
  const p0=4*(r(py,h)*w+r(px,w))
  m[k+10]=clip(128+(p[p0]-p[p0+2])*1.4)
  m[k+11]=clip(128+(2*p[p0+1]-p[p0]-p[p0+2])*1.2)
  m[k+12]=clip(175+52*Math.log2(12*s/h))
  m[k+13]=clip(64+128*py/h)
  m[k+14]=clip(350*Math.abs(px/w-.5))
 }
 return {U,V,m,s}
}
