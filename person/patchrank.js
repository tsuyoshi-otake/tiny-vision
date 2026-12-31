// Symmetric HOG at a refined candidate, plus transverse color contrasts.
function patchDescriptor(p,W,H,b){
 const raster=rasterOf(p)
 if(raster)return raster.kernels.patch(raster,b,false)
 const dims=5,U=10,V=16,w=U*dims,h=V*dims,n=U*V
 let g=p
 const x=b.x+b.w*.5,s=b.h/12,t=s/5
 const x0=x-5*s,y0=b.y-2*s
 const offsets=new Int32Array(w)
 for(let i=0;i<w;i++)offsets[i]=4*Math.min(W-1,Math.max(0,Math.floor(x0+t*(i+.5))))
 // Read the source pixels directly through row offsets. Byte RGBA
 // samples are represented exactly in the previous Float32 buffer.
 const rows=new Float64Array(h)
 for(let i=0;i<h;i++)rows[i]=4*W*Math.min(H-1,Math.max(0,Math.floor(y0+t*(i+.5))))
 // Other array-like inputs may contain fractional doubles. Keep
 // the original Float32 sampling for them without copying a full image.
 if(!(p instanceof Uint8Array||p instanceof Uint8ClampedArray)){
  g=new Float32Array(w*h*3)
  for(let y=0,k=0;y<h;y++){
   const base=rows[y]
   rows[y]=k
   for(let i=0;i<w;i++){
    const j=base+offsets[i]
    g[k++]=p[j];g[k++]=p[j+1];g[k++]=p[j+2]
   }
  }
  for(let i=0;i<w;i++)offsets[i]=3*i
 }
 const hist=new Float32Array(n*8),spectra=new Float32Array(n*3)
 for(let y=2;y<h-3;y++)for(let i=2;i<w-3;i++){
  const z=rows[y]+offsets[i],l=rows[y]+offsets[i-1],r0=rows[y]+offsets[i+1],a0=rows[y-1]+offsets[i],a1=rows[y+1]+offsets[i]
  // Strict comparisons retain the first channel on ties.
  const x0=g[r0]-g[l],x1=g[r0+1]-g[l+1],x2=g[r0+2]-g[l+2]
  const y0=g[a1]-g[a0],y1=g[a1+1]-g[a0+1],y2=g[a1+2]-g[a0+2]
  const l0=x0*x0+y0*y0,l1=x1*x1+y1*y1,l2=x2*x2+y2*y2
  const m=l1>l0?l1:l0,mag=Math.sqrt(l2>m?l2:m)
  const dx=l2>m?x2:l1>l0?x1:x0,dy=l2>m?y2:l1>l0?y1:y0
  const angle=Math.atan2(dy,dx)*8/Math.PI+8,bin=angle|0,f=angle-bin
  const xx=(i-2)/dims,yy=(y-2)/dims,u=xx|0,v=yy|0,px=xx-u,py=yy-v
  // Skip cells with exactly zero spatial weight. Retain raster order.
  const i0=v*U+u,r=g[z],gr=g[z+1],bl=g[z+2],d0=bin&7,d1=(bin+1)&7
  {
   const k=i0,a=8*k,b=3*k,q=(1-py)*(1-px),x=q*mag
   hist[a+d0]+=x*(1-f)
   hist[a+d1]+=x*f
   spectra[b]+=q*r/25
   spectra[b+1]+=q*gr/25
   spectra[b+2]+=q*bl/25
  }
  if(px){
   const k=i0+1,a=8*k,b=3*k,q=(1-py)*px,x=q*mag
   hist[a+d0]+=x*(1-f)
   hist[a+d1]+=x*f
   spectra[b]+=q*r/25
   spectra[b+1]+=q*gr/25
   spectra[b+2]+=q*bl/25
  }
  if(!py)continue
  {
   const k=i0+U,a=8*k,b=3*k,q=py*(1-px),x=q*mag
   hist[a+d0]+=x*(1-f)
   hist[a+d1]+=x*f
   spectra[b]+=q*r/25
   spectra[b+1]+=q*gr/25
   spectra[b+2]+=q*bl/25
  }
  if(px){
   const k=i0+U+1,a=8*k,b=3*k,q=py*px,x=q*mag
   hist[a+d0]+=x*(1-f)
   hist[a+d1]+=x*f
   spectra[b]+=q*r/25
   spectra[b+1]+=q*gr/25
   spectra[b+2]+=q*bl/25
  }
 }
 const pow=new Float32Array(n),norm=new Float32Array(n)
 for(let j=0;j<hist.length;j++)pow[j>>3]+=hist[j]*hist[j]
 for(let j=0;j<n-U-1;j++)norm[j]=1/Math.sqrt(2000+pow[j]+pow[j+1]+pow[j+U]+pow[j+U+1])
 const a=new Float32Array(448+14*8)
 for(let j=1;j<15;j++){
  const q=j*10
  for(let i=1;i<=8;i++){
   const pos=q+i
   for(let b=0;b<8;b++){
    const z=hist[pos*8+b]
    const k=(j-1)*32+(i<5?i-1:8-i)*8+(i<5?b:(-b)&7)
    a[k]+=Math.min(.25,z*norm[pos])+Math.min(.25,z*norm[pos-1])+Math.min(.25,z*norm[pos-U])+Math.min(.25,z*norm[pos-U-1])
   }
  }
  const dist=(l,r)=>{let s=0;for(let c=0;c<3;c++)s+=Math.abs(spectra[3*(q+l)+c]-spectra[3*(q+r)+c]);return Math.log1p(s/50)}
  const m=448+(j-1)*8
  a[m]=dist(4,5);a[m+1]=dist(3,6);a[m+2]=dist(2,7);a[m+3]=dist(1,8)
  a[m+4]=dist(1,4)+dist(8,5);a[m+5]=dist(2,4)+dist(7,5)
  a[m+6]=(spectra[(q+4)*3]+spectra[(q+5)*3]-spectra[(q+4)*3+2]-spectra[(q+5)*3+2])/80
  a[m+7]=Math.log1p((pow[q+4]+pow[q+5])/(5000+pow[q+2]+pow[q+7]))
 }
 return a
}
// Input bytes: 120 for existing first stage, 112 signed 4-bit pairs,
// 3 little-endian halfs (scale, gain, intercept), threshold+128 and one unused byte.
function patchVector(p,w,h,d){
 const raster=rasterOf(p)
 if(raster)return raster.kernels.patch(raster,d,true)
 const a=patchDescriptor(p,w,h,d),v=new Float32Array(224)
 let k=0
 for(let j=0;j<448;j+=8){
  v[k++]=a[j]
  v[k++]=a[j+4]
  v[k++]=a[j+1]+a[j+7]-a[j+3]-a[j+5]
 }
 for(let j=448;j<560;j+=8){
  v[k++]=a[j]
  v[k++]=a[j+1]
  v[k++]=a[j+4]
  v[k++]=a[j+6]
 }
 return v
}
class PatchHead extends PostHead {
 constructor(bytes){
  const off=bytes.length-120
  if(![120,240,300].includes(off))throw Error('Bad patch weights')
  super(bytes.subarray(0,off),(bytes[off+118]-128)/100)
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
  function half(k){
   const a=v.getUint16(k,true),e=(a>>10)&31,m=a&1023
   return (a&32768?-1:1)*(e?2**(e-15)*(1+m/1024):m*2**-24)
  }
  this.w=new Int8Array(224)
  for(let j=0;j<224;j++){
   const q=(bytes[off+(j>>1)]>>(4*(j&1)))&15
   this.w[j]=q>=8?q-16:q
  }
  this.scale=half(off+112)
  this.gain=half(off+114)
  this.intercept=half(off+116)
 }
 score(p,w,h,d,q){
  const x=patchVector(p,w,h,d)
  let sum=0
  for(let i=0;i<224;i++)sum+=this.w[i]*x[i]
  return this.scale*sum+this.gain*q+this.intercept
 }
 detect(raw,p,W,H,limit=.7){
  const out=[]
  for(let d of cluster(raw,W,H)){
   const q=this.predict(appearance(d,p,W,H))
   const score=this.score(p,W,H,d,q)+.7-this.threshold
   if(score>=limit)out.push({x:d.x,y:d.y,w:d.w,h:d.h,score,pad:d.xf[65]<Math.LN2?d.w/32:0,label:'person'})
  }
  return out.sort((a,b)=>b.score-a.score)
 }
}
