// A symmetric 8x14 cell detector. One byte supplies three signed coefficients.
function expand64(bytes,n=3,first=11){
 const result=[]
 for(let v of bytes){
  let t=BigInt(v)**BigInt(first)
  for(let k=0;k<n;k++,t*=BigInt(v))result.push(Number(BigInt.asIntN(64,t)>>57n))
 }
 return result
}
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
function layer(f,w,h,s,ox=0,oy=0){
 const U=Math.ceil(w/s)+6,V=Math.ceil(h/s)+4,W=U*5,H=V*5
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
 return {U,V,z,s,ox,oy}
}
function bounds(o,i,j){
 const s=o.s
 return {x:(i+1-3+o.ox)*s,y:(j+1-2+o.oy)*s,w:6*s,h:12*s}
}
function window448(o,i,j,b){
 for(let y=0,k=0;y<14;y++)for(let x=0;x<4;x++){
  let l=((j+y)*o.U+i+x)*8,r=l+(7-2*x)*8
  for(let t=0;t<8;t++)b[k++]=o.z[l+t]+o.z[r+((-t)&7)]
 }
}
class BodyDetector {
 constructor(bin){
  let w=expand64(bin.subarray(0,150)),view=new DataView(bin.buffer,bin.byteOffset)
  this.bias=view.getFloat32(150,true);this.scale=view.getFloat32(154,true)
  this.weights=new Int8Array(896)
  for(let y=0,k=0;y<14;y++)for(let x=0;x<4;x++)for(let c=0;c<8;c++,k++){
   this.weights[64*y+x*8+c]=this.weights[64*y+(7-x)*8+((-c)&7)]=w[k]
  }
 }
 raw(data,width,height,minH=64,step=1.16){
  const f=integral(data,width,height),res=[],w=this.weights
  for(let s=minH/12;s<=height/11;s*=step){
   const o=layer(f,width,height,s),{U,V,z}=o
   for(let j=1;j<=V-15;j++)for(let i=0;i<=U-8;i++){
    let p=0
    for(let y=0,k=0;y<14;y++){
     let start=((j+y)*U+i)*8
     for(let x=start;x<start+64;x++)p+=z[x]*w[k++]
    }
    let score=p*this.scale+this.bias
    if(score>-1.6)res.push({...bounds(o,i,j),score,label:'person'})
   }
  }
  return res.sort((a,b)=>b.score-a.score).slice(0,1000)
 }
 group(raw,limit=.7){
  const height=raw.reduce((mx,b)=>Math.max(mx,b.y+b.h),1)
  let out=[]
  for(let r of raw){
   if(r.score<-.55)break
   if(out.some(o=>iou(o,r)>.31))continue
   let x=0,y=0,w=0,h=0,v=0,n=0,energy=0
   for(let b of raw){
    if(b.score<r.score-2.3)break
    if(iou(b,r)>.55){
     energy+=Math.exp((b.score-r.score)*1.4)
     if(b.score<r.score-1.1)continue
     let a=Math.exp((b.score-r.score)*2)
     x+=a*b.x;y+=a*b.y;w+=a*b.w;h+=a*b.h;v+=a;n++
    }
   }
   const score=r.score+.52*Math.log2(Math.min(1.2,r.h*3/height))+.42*(Math.log(energy)-1.3)
   out.push({...r,x:(x+.05*w)/v,y:y/v,w:.90*w/v,h:h/v,n,score})
   if(out.length>=80)break
  }
  return out.filter(d=>d.score>=limit).sort((a,b)=>b.score-a.score)
 }
 detect(data,width,height,limit=.7,minH=64,step=1.16){
  return this.group(this.raw(data,width,height,minH,step),limit)
 }
}
