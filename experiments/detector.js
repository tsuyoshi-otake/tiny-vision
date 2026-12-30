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
  const px=(x-2.5)*s,py=(y-1.5)*s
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
const tileCode='AGFzbQEAAAABCwFgB39/f39/f38AAwIBAAUDAQABBxECBm1lbW9yeQIABGxpbmUAAAqiBAGfBAIEfxB7A0AgBP0ABAAhDyAE/QAEECEQIAT9AAQgIREgBP0ABAAhEiAE/QAEECETIAT9AAQgIRQgBP0ABAAhFSAE/QAEECEWIAT9AAQgIRcgBP0ABAAhGCAE/QAEECEZIAT9AAQgIRogAyEJIAAhB0EDIQoDQCAHIQgDQCAJ/QAEACEMIAn9AAQQIQ0gCf0ABCAhDiAIIAVBAGxq/QkCACELIA8gCyAM/eYB/eQBIQ8gECALIA395gH95AEhECARIAsgDv3mAf3kASERIAggBUEBbGr9CQIAIQsgEiALIAz95gH95AEhEiATIAsgDf3mAf3kASETIBQgCyAO/eYB/eQBIRQgCCAFQQJsav0JAgAhCyAVIAsgDP3mAf3kASEVIBYgCyAN/eYB/eQBIRYgFyALIA795gH95AEhFyAIIAVBA2xq/QkCACELIBggCyAM/eYB/eQBIRggGSALIA395gH95AEhGSAaIAsgDv3mAf3kASEaIAlBMGohCSAIQQRqIQggCCAHIAVBA2xqSQ0ACyAHIAZqIQcgCkEBayIKDQALIAEgD/0LBAAgASAQ/QsEECABIBH9CwQgIAEgEv0LBDAgASAT/QsEQCABIBT9CwRQIAEgFf0LBGAgASAW/QsEcCABIBf9CwSAASABIBj9CwSQASABIBn9CwSgASABIBr9CwSwASAAIAVBBGxqIQAgAUHAAWohASABIAJJDQALCw=='
// Weights are in order [out, in, y, x]. Reorder once for the dense kernels.
function readWeights(bytes) {
 if(bytes.length!==2298)throw Error('Expected 2298 bytes')
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
 function fp(i){
  let a=view.getUint16(i,true),e=a>>10&31,r=a&1023
  return (a&32768?-1:1)*(e?2**(e-15)*(1+r/1024):r*2**-24)
 }
 const conv=[]
 for(let i=0,k=0;i<4;i++){
  const c=i?12:15,weights=new Float32Array(9*c*12),bias=new Float32Array(12)
  for(let j=0;j<12;j++){
   const off=2066+(12*i+j)*4,scale=fp(off)
   bias[j]=fp(off+2)
   for(let t=0;t<c;t++)for(let p=0;p<9;p++,k+=3){
    let z=(view.getUint16(k>>>3,true)>>>(k&7))&7
    weights[(p*c+t)*12+j]=(z>=4?z-8:z)*scale
   }
  }
  conv.push({c,weights,bias,d:[1,1,2,3][i]})
 }
 const head=new Float32Array(60),bias=new Float32Array(5)
 for(let i=0;i<5;i++){
  let s=2**((bytes[2288+i]-128)/16)
  bias[i]=view.getInt8(2293+i)/48
  for(let j=i*12;j<i*12+12;j++){
   let v=bytes[2258+(j>>1)]>>((j&1)*4)&15
   head[j]=(v>=8?v-16:v)*s
  }
 }
 return {conv,head,bias}
}
const shifts=[44,44,44,44,44,44,44,44,137,115,142,124,94,128,90]
const divisors=[37,37,37,37,37,37,37,37,42,64,54,45,60,64,81]
const reversed=[0,7,6,5,4,3,2,1,8,9,10,11,12,13,14]
class GridNet {
 constructor(bytes,simd=true){
  Object.assign(this,readWeights(bytes))
  if(simd)try{
   const bin=Uint8Array.from(atob(tileCode),x=>x.charCodeAt(0))
   this.wasm=new WebAssembly.Instance(new WebAssembly.Module(bin)).exports
  }catch(e){} // The same convolution is available without SIMD.
 }
 allocate(n){
  if(this.capacity>=n)return
  const total=6000+2*n
  if(this.wasm){
   const m=this.wasm.memory
   if(m.buffer.byteLength<total*4)m.grow(Math.ceil((total*4-m.buffer.byteLength)/65536))
   this.a=new Float32Array(m.buffer)
  }else this.a=new Float32Array(total)
  this.capacity=n
  let off=0
  for(let l of this.conv){
   l.wp=off;this.a.set(l.weights,off);off+=l.weights.length
   l.bp=off;this.a.set(l.bias,off);off+=12
  }
 }
 once(grid,flip,out){
  let {m,U:W,V:H}=grid
  const a=this.a
  let src=6000,dst=src+this.capacity
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
   let k=(y*W+x)*15,t=src+(y*W+(flip?W-1-x:x))*15
   for(let j=0;j<15;j++)a[t+j]=(m[k+(flip?reversed[j]:j)]-shifts[j])/divisors[j]
  }
  for(let {d,c,wp,bp,weights,bias} of this.conv){
   const u=W-2,v=H-2*d
   if(this.wasm){
    const line=this.wasm.line
    for(let y=0;y<v;y++)line(4*(src+y*W*c),4*(dst+y*u*12),4*(dst+(y+1)*u*12),4*wp,4*bp,4*c,4*d*W*c)
   }else{
    for(let y=0;y<v;y++)for(let x=0;x<u;x++)for(let j=0;j<12;j++){
     let s=bias[j],t=j
     for(let h=0;h<3;h++){
      let b=src+((y+h*d)*W+x)*c
      for(let i=b;i<b+3*c;i++,t+=12)s+=a[i]*weights[t]
     }
     a[dst+(y*u+x)*12+j]=s
    }
   }
   for(let i=dst,end=i+u*v*12;i<end;i++)a[i]=a[i]/(1+Math.exp(-a[i]))
   let b=src;src=dst;dst=b;W=u;H=v
  }
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
   const k=src+(y*W+x)*12,t=(y*W+(flip?W-1-x:x))*5
   for(let j=0;j<5;j++){
    let s=this.bias[j]
    for(let i=0;i<12;i++)s+=a[k+i]*this.head[j*12+i]
    out[t+j]+=flip&&j===1?-s:s
   }
  }
 }
 run(grid,flip=true){
  this.allocate(grid.U*grid.V*15+64)
  const out=new Float32Array((grid.U-8)*(grid.V-14)*5)
  this.once(grid,false,out)
  if(flip){
   this.once(grid,true,out)
   for(let j=0;j<out.length;j++)out[j]*=.5
  }
  return out
 }
}
// Convert regressions relative to the anchor and keep the strongest hypotheses per level.
function cells(z,U,s,ox=0,oy=0,stretch=1) {
 const a=[]
 for(let i=0,k=0;i<z.length;i+=5,k++){
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,z[i+4]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(1.35,z[i+3]))/2.25)*stretch
  const x=s*(k%(U-8)+1.5+ox+z[i+1])*stretch
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s})
 }
 return a.sort((a,b)=>b.score-a.score).slice(0,60)
}
function consensus(raw,width,height,cfg={}){
 const {limit=15,vote=1.5,context=.25,prior=.2,vertical=.5,central=0,weight=4,power=3,cut=.35,ev=1,correction=0,threshold=1.2,solo=0}=cfg
 let z=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const out=[]
 while(z.length&&out.length<limit){
  const b=z[0]
  let x=0,y=0,w=0,h=0,t=0
  for(let e of z){
   const u=iou(e,b)
   if(u>.45){
    const k=Math.exp(weight*(e.score-b.score))*u**3
    t+=k;x+=k*(e.x+e.w*.5);y+=k*(e.y+e.h*.5);w+=k*e.w;h+=k*e.h
   }
  }
  x/=t;y/=t;w/=t;h/=t
  const d={x:x-.5*w,y:y-.5*h,w,h,label:'person'}
  const scale=new Map(),rem=[]
  for(let e of z){
   const u=iou(e,d)
   if(u>=.4){
    const v=Math.exp(ev*(e.score-b.score))*u**power
    if(v>(scale.get(e.s)||0))scale.set(e.s,v)
   }
   if(u<cut&&e!==b)rem.push(e)
  }
  let support=0
  for(let v of scale.values())support+=v
  d.score=b.score+vote*Math.log(Math.max(.001,support))+prior*Math.log(h/height/.4)-vertical*Math.abs(y/height-.55)-central*Math.abs(x/width-.5)+correction*Math.log(t)
  z=rem;out.push(d)
 }
 const old=out.map(e=>e.score)
 for(let [i,d] of out.entries()){
  let mass=0
  for(let [j,e] of out.entries()){
   const span=Math.max(d.h,e.h)
   if(Math.abs(d.x-e.x+.5*(d.w-e.w))<.22*span)continue
   const dy=(d.y-e.y+.5*(d.h-e.h))/span
   const rel=Math.log(d.h/e.h)
   mass+=Math.exp(-100*dy*dy-rel*rel)/(1+Math.exp(4*(1-old[j])))
  }
  d.score+=context*Math.log1p(mass)+.7-threshold
 }
 out.sort((a,b)=>b.score-a.score)
 if(out.length)out[0].score+=solo
 return out
}
class BodyDetector{
 constructor(bytes){
  this.net=new GridNet(bytes)
  this.options={solo:.6,vote:1,correction:.12,context:.4,threshold:.925}
 }
 raw(p,w,h,minH=64,step=1.18,flip=true){
  const f=integral(p,w,h),raw=[]
  for(let s=minH*1.125/12;s<h/9.6;s*=step){
    const g=layer(f,w,h,s,p)
    if(g.U<9||g.V<15)continue
    raw.push(...cells(this.net.run(g,flip),g.U,s))
  }
  return raw
 }
 detect(p,w,h,limit=.7,minH=64){
  const raw=this.raw(p,w,h,minH)
  return consensus(raw,w,h,this.options).filter(b=>b.score>=limit)
 }
}
