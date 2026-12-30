// Gradient descriptor centered on the head, with the shoulder line below.
// Horizontal reflection shares the same coefficients.
function headPatch(p,w,h,x,y,scale){
 const W=30,H=36,n=120,a=new Float32Array(W*H),hist=new Float32Array(n*8)
 const u=new Int32Array(W)
 for(let i=0;i<W;i++)u[i]=Math.max(0,Math.min(w-1,Math.floor(x+(i-14.5)*scale/15)))
 for(let j=0;j<H;j++){
  const base=w*Math.max(0,Math.min(h-1,Math.floor(y+(j-12)*scale/15)))
  for(let i=0;i<W;i++){
   const q=(base+u[i])*4
   a[j*W+i]=(p[q]+2*p[q+1]+p[q+2])*.25
  }
 }
 for(let j=1;j<H-2;j++)for(let i=1;i<W-2;i++){
  const z=j*W+i,dx=a[z+1]-a[z-1],dy=a[z+W]-a[z-W],mag=Math.sqrt(dx*dx+dy*dy)
  if(mag<1)continue
  const t=Math.atan2(dy,dx)*8/Math.PI+8,k=t|0
  const cx=(i-1)/3,cy=(j-1)/3,ix=cx|0,iy=cy|0,fx=cx-ix,fy=cy-iy
  for(let v=0;v<2;v++)for(let b=0;b<2;b++){
   const q=((iy+v)*10+ix+b)*8,d=mag*(v?fy:1-fy)*(b?fx:1-fx)
   hist[q+(k&7)]+=d*(1-(t-k))
   hist[q+((k+1)&7)]+=d*(t-k)
  }
 }
 const norm=new Float32Array(n),pow=new Float32Array(n)
 for(let i=0;i<8*n;i++)pow[i>>3]+=hist[i]*hist[i]
 for(let i=0;i<n-11;i++)norm[i]=1/Math.sqrt(1200+pow[i]+pow[i+1]+pow[i+10]+pow[i+11])
 const out=new Float32Array(360)
 for(let j=1;j<=10;j++)for(let i=1;i<=8;i++){
  const q=j*10+i,d=(j-1)*4+(i<5?i-1:8-i)
  for(let k=0;k<8;k++){
   const z=hist[8*q+k]
   out[8*d+(i<5?k:(-k)&7)]+=Math.min(.25,z*norm[q])+Math.min(.25,z*norm[q-1])+Math.min(.25,z*norm[q-10])+Math.min(.25,z*norm[q-11])
  }
  out[320+d]+=Math.log1p(pow[q]/1000)
 }
 return out
}
function headSamples(p,w,h,b,visit){
 const x=b.x+.5*b.w,z=.12*b.h+.16*b.w,y=b.y+.54*z
 visit(x,y,z)
 for(const dx of [-1,1])visit(x+dx*.42*z,y,z)
 visit(x,y+.36*z,z*1.24)
 visit(x,y-.22*z,z*.83)
}

function headLikelihood(p,w,h,b,params){
 const d=new DataView(params.buffer,params.byteOffset,372)
 let best=-Infinity
 headSamples(p,w,h,b,(x,y,s)=>{
  const f=headPatch(p,w,h,x,y,s)
  let a=0,t=0
  for(let i=0;i<320;i++)a+=f[i]*d.getInt8(i)
  for(let i=320;i<360;i++)t+=f[i]*d.getInt8(i)
  const z=a*d.getFloat32(360,true)+t*d.getFloat32(364,true)+d.getFloat32(368,true)
  best=Math.max(best,z)
 })
 return best
}
