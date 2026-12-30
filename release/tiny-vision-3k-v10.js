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
const tileCode='AGFzbQEAAAABDAFgCH9/f39/f39/AAMCAQAFAwEAAQcRAgZtZW1vcnkCAARsaW5lAAAKpwUBpAUCBH8VewNAIAT9AAQAIREgBP0ABBAhEiAE/QAEICETIAT9AAQwIRQgBP0ABAAhFSAE/QAEECEWIAT9AAQgIRcgBP0ABDAhGCAE/QAEACEZIAT9AAQQIRogBP0ABCAhGyAE/QAEMCEcIAT9AAQAIR0gBP0ABBAhHiAE/QAEICEfIAT9AAQwISAgAyEKIAAhCEEDIQsDQCAIIQkDQCAK/QAEACENIAr9AAQQIQ4gCv0ABCAhDyAK/QAEMCEQIAkgBUEAbGr9CQIAIQwgESAMIA395gH95AEhESASIAwgDv3mAf3kASESIBMgDCAP/eYB/eQBIRMgFCAMIBD95gH95AEhFCAJIAVBAWxq/QkCACEMIBUgDCAN/eYB/eQBIRUgFiAMIA795gH95AEhFiAXIAwgD/3mAf3kASEXIBggDCAQ/eYB/eQBIRggCSAFQQJsav0JAgAhDCAZIAwgDf3mAf3kASEZIBogDCAO/eYB/eQBIRogGyAMIA/95gH95AEhGyAcIAwgEP3mAf3kASEcIAkgBUEDbGr9CQIAIQwgHSAMIA395gH95AEhHSAeIAwgDv3mAf3kASEeIB8gDCAP/eYB/eQBIR8gICAMIBD95gH95AEhICAKQcAAaiEKIAlBBGohCSAJIAggBSAHbGpJDQALIAggBmohCCALQQFrIgsNAAsgASAR/QsEACABIBL9CwQQIAEgE/0LBCAgASAU/QsEMCABIBX9CwRAIAEgFv0LBFAgASAX/QsEYCABIBj9CwRwIAEgGf0LBIABIAEgGv0LBJABIAEgG/0LBKABIAEgHP0LBLABIAEgHf0LBMABIAEgHv0LBNABIAEgH/0LBOABIAEgIP0LBPABIAAgBUEEbGohACABQYACaiEBIAEgAkkNAAsL'
// Half of each set of filters is stored. The second half is its reflected image.
const shifts=[44,44,44,44,44,44,44,44,137,115,142,124,94,128,90]
const divisors=[37,37,37,37,37,37,37,37,42,64,54,45,60,64,81]
const reversed=[0,7,6,5,4,3,2,1,8,9,10,11,12,13,14]
function readWeights(bytes){
 if(bytes.length!==2035)throw Error('Expected 2035 unpacked bytes')
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
 function fp(i){
  let a=view.getUint16(i,true),e=a>>10&31,r=a&1023
  return (a&32768?-1:1)*(e?2**(e-15)*(1+r/1024):r*2**-24)
 }
 const conv=[]
 for(let i=0,k=0;i<5;i++){
  const c=i?16:15,kw=i===4?1:3,weights=new Float32Array(3*kw*c*16),bias=new Float32Array(16)
  for(let j=0;j<8;j++){
   const off=1845+(8*i+j)*4,scale=fp(off)
   bias[j]=bias[j+8]=fp(off+2)
   for(let t=0;t<c;t++)for(let p=0;p<3*kw;p++,k+=3){
    let z=(view.getUint16(k>>>3,true)>>>(k&7))&7
    z=(z>=4?z-8:z)*scale
    const r=i?(t^8):reversed[t],pos=p+kw-1-2*(p%kw)
    weights[(p*c+t)*16+j]=weights[(pos*c+r)*16+j+8]=z
   }
  }
  conv.push({c,kw,weights,bias,d:[1,1,1,2,2][i]})
 }
 const head=new Float32Array(80),bias=new Float32Array(5)
 for(let i=0;i<5;i++){
  let s=2**((bytes[2025+i]-128)/16)
  bias[i]=view.getInt8(2030+i)/48
  for(let j=0;j<8;j++){
   let b=i*8+j,v=(bytes[2005+(b>>1)]>>((b&1)*4))&15
   head[i*16+j]=(v>=8?v-16:v)*s
   head[i*16+j+8]=head[i*16+j]*(i===1?-1:1)
  }
 }
 return {conv,head,bias}
}
class GridNet {
 constructor(bytes,simd=true){
  Object.assign(this,readWeights(bytes))
  if(simd)try{
   const bin=Uint8Array.from(atob(tileCode),x=>x.charCodeAt(0))
   this.wasm=new WebAssembly.Instance(new WebAssembly.Module(bin)).exports
  }catch(e){}
 }
 allocate(n){
  if(this.capacity>=n)return
  const total=10000+2*n
  if(this.wasm){
   const m=this.wasm.memory
   if(m.buffer.byteLength<total*4)m.grow(Math.ceil((total*4-m.buffer.byteLength)/65536))
   this.a=new Float32Array(m.buffer)
  }else this.a=new Float32Array(total)
  this.capacity=n
  let off=0
  for(let l of this.conv){
   l.wp=off;this.a.set(l.weights,off);off+=l.weights.length
   l.bp=off;this.a.set(l.bias,off);off+=16
  }
 }
 run(grid){
  let {m,U:W,V:H}=grid
  this.allocate(W*H*16+128)
  const a=this.a
  let src=10000,dst=src+this.capacity
  for(let k=0;k<m.length;k+=15)for(let j=0;j<15;j++)a[src+k+j]=(m[k+j]-shifts[j])/divisors[j]
  for(let {d,c,kw,wp,bp,weights,bias} of this.conv){
   const u=W-kw+1,v=H-2*d
   if(this.wasm){
    const line=this.wasm.line
    for(let y=0;y<v;y++)line(4*(src+y*W*c),4*(dst+y*u*16),4*(dst+(y+1)*u*16),4*wp,4*bp,4*c,4*d*W*c,kw)
   }else{
    for(let y=0;y<v;y++)for(let x=0;x<u;x++)for(let j=0;j<16;j++){
     let s=bias[j],t=j
     for(let h=0;h<3;h++){
      let b=src+((y+h*d)*W+x)*c
      for(let i=b;i<b+kw*c;i++,t+=16)s+=a[i]*weights[t]
     }
     a[dst+(y*u+x)*16+j]=s
    }
   }
   for(let i=dst,end=i+u*v*16;i<end;i++)a[i]=a[i]/(1+Math.exp(-a[i]))
   let b=src;src=dst;dst=b;W=u;H=v
  }
  const out=new Float32Array(W*H*5)
  out.fm=new Float32Array(W*H*12)
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
   const u=y*W+x,k=src+u*16
   for(let j=0;j<8;j++){
    out.fm[u*12+j]=(a[k+j]+a[k+j+8])*.5
    if(j<4)out.fm[u*12+8+j]=Math.abs(a[k+j]-a[k+j+8])*.5
   }
   for(let j=0;j<5;j++){
    let s=this.bias[j]
    for(let i=0;i<16;i++)s+=a[k+i]*this.head[j*16+i]
    out[u*5+j]=s
   }
  }
  return out
 }
}
// rANS. First 7 of 8 frequencies are stored, total 256. State always fits uint32.
function expandDetector(bytes) {
 const f=Array.from(bytes.subarray(0,7))
 f.push(256-f.reduce((a,b)=>a+b,0))
 const table=new Uint8Array(256),start=[]
 for(let i=0,n=0;i<8;i++){
  if(f[i]<=0)throw Error('Invalid rANS table')
  start.push(n);table.fill(i,n,n+f[i]);n+=f[i]
 }
 let state=new DataView(bytes.buffer,bytes.byteOffset).getUint32(7,true),p=11
 const dst=new Uint8Array(2035)
 for(let k=0;k<14760;k+=3){
  let b=state&255,v=table[b],j=k>>3,s=k&7
  dst[j]|=v<<s
  if(s>5)dst[j+1]|=v>>(8-s)
  state=(state>>>8)*f[v]+b-start[v]
  while(state<8388608){
   if(p>=bytes.length)throw Error('Truncated detector')
   state=state*256+bytes[p++]
  }
 }
 if(state!==8388608)throw Error('Bad rANS end state')
 if(p+190>bytes.length)throw Error('Truncated weights')
 dst.set(bytes.subarray(p,p+190),1845)
 return {raw:dst,length:p+190}
}
// Group grid predictions. Every element has x,y,w,h (top-left boxes), score, s and 12-D f.
function cluster(raw,W,H){
 let z=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const out=[]
 while(z.length&&out.length<15){
  const b=z[0]
  let x=0,y=0,w=0,h=0,t=0
  for(let e of z){
   const u=iou(e,b)
   if(u>.45){
    const k=Math.exp(4*(e.score-b.score))*u**3
    t+=k;x+=k*(e.x+e.w*.5);y+=k*(e.y+e.h*.5);w+=k*e.w;h+=k*e.h
   }
  }
  x/=t;y/=t;w/=t;h/=t
  const d={x:x-.5*w,y:y-.5*h,w,h,cx:x,cy:y,label:'person'}
  const scale=new Map(),rem=[]
  const q=new Float64Array(12),qq=new Float64Array(12)
  let g=0,dx=0,dy=0,dh=0,dr=0,dl=0,ds=0,as=0,sx=0,sy=0,tw=0,spread=0,peak=0,left=0,right=0,up=0,down=0
  for(let e of z){
   const u=iou(e,d)
   if(u>=.4){
    const a=e.score-b.score,v=Math.exp(a)*u**3
    if(v>(scale.get(e.s)||0))scale.set(e.s,v)
    const k=Math.exp(2*a)*u**2
    const rx=(e.x+e.w*.5-x)/w,ry=(e.y+e.h*.5-y)/h
    const rz=Math.log(e.s*12/h)
    g+=k;dx+=k*rx*rx;dy+=k*ry*ry;dh+=k*Math.log(e.h/h)**2;dr+=k*Math.log(e.w*h/e.h/w)**2
    dl+=k*a;ds+=k*rz*rz;as+=k*rz
    sx+=k*rx*rz;sy+=k*ry*rz;tw+=k*k;spread+=k*(1-u);peak+=k*u**6
    left+=k*(rx<-.04);right+=k*(rx>.04);up+=k*(ry<-.025);down+=k*(ry>.025)
    if(e.f)for(let j=0;j<12;j++){q[j]+=e.f[j]*k;qq[j]+=e.f[j]*e.f[j]*k}
   }
   if(u<.35&&e!==b)rem.push(e)
  }
  if(!(g>0)||!scale.size||!(tw>0)){z=rem;continue}
  let support=0,sharp=0
  for(let v of scale.values()){support+=v;sharp+=v*v}
  const S=Math.log(Math.max(.001,support)),T=Math.log(t)
  const lr=Math.log(h/H/.4),cy=Math.abs(y/H-.55)
  const la=Math.log(w/h/.37),top=d.y/H,bot=(d.y+h)/H
  const edge=Math.min(d.x,W-d.x-w)/h
  d.pre=b.score+S+.2*lr-.5*cy+.12*T
  d.xf=[b.score,S,T,d.pre,lr,cy*4,Math.abs(x/W-.5)*3,(y/H-.5)*3,
   Math.log(h/160),la*3,Math.abs(la)*3,Math.min(0,la)*4,
   Math.min(edge,.1)*10,Math.min(top,.1)*10,Math.min(1-bot,.1)*10,Math.abs(bot-.8)*3,
   Math.log(b.s*12/h)*6,Math.abs(Math.log(b.s*12/h))*6,Math.abs(b.x+b.w*.5-x)/w*20,Math.abs(b.y+b.h*.5-y)/h*30,
   Math.log(g),scale.size/4,sharp/support,Math.log(g*g/tw),
   Math.sqrt(dx/g)*10,Math.sqrt(dy/g)*15,Math.sqrt(dh/g)*8,Math.sqrt(dr/g)*6,
   dl/g*2,Math.sqrt(ds/g)*6,as/g*8,sx/g*100,sy/g*100,
   spread/g*5,peak/g*4,Math.min(left,right)/g*5,Math.min(up,down)/g*5,
   Math.abs(left-right)/g*3,Math.abs(up-down)/g*3,Math.log(t/g)*2]
  for(let j=0;j<12;j++)d.xf.push(q[j]/g*3)
  for(let j=0;j<12;j++)d.xf.push(Math.sqrt(Math.max(0,qq[j]/g-(q[j]/g)**2))*6)
  out.push(d);z=rem
 }
 for(let d of out){
  let mass=0,head=0,feet=0,any=0,same=0,center=0,upper=0,lower=0
  let large=0,small=0,near=0,all=0,num=0,ov=0,max=-3
  for(let e of out){
   if(e===d)continue
   max=Math.max(max,e.pre);num+=e.pre>d.pre
   const span=Math.max(d.h,e.h),dx=Math.abs(d.cx-e.cx)/span,dy=(d.cy-e.cy)/span,rel=Math.log(d.h/e.h)
   const m=1/(1+Math.exp(4*(1-e.pre)))
   const a=1/(1+Math.exp(3*(.25-e.pre)))
   all+=a;any+=m
   ov+=a*iou(e,d)
   if(dx<.22){
    center+=a
    upper+=a*(dy>.15)
    lower+=a*(dy<-.15)
    large+=a*(rel<-.35)
    small+=a*(rel>.35)
   }else{
    const dh=(d.h-e.h)/span
    mass+=Math.exp(-100*dy*dy-rel*rel)*m
    head+=Math.exp(-50*(dy-.45*dh)**2-rel*rel)*a
    feet+=Math.exp(-50*(dy+.45*dh)**2-rel*rel)*a
    same+=a*Math.exp(-6*rel*rel)
    near+=a*Math.exp(-2*dx*dx-10*dy*dy)
   }
  }
  d.score=d.pre+.4*Math.log1p(mass)
  d.xf.push(Math.log1p(mass),Math.log1p(head),Math.log1p(feet),Math.log1p(same),
   Math.log1p(near),Math.log1p(any),Math.log1p(all),Math.log1p(center),
   Math.log1p(upper),Math.log1p(lower),Math.log1p(large),Math.log1p(small),
   Math.log1p(ov)*2,Math.log1p(num),max,d.pre-max,d.score)
 }
 out.sort((a,b)=>b.score-a.score)
 for(let i=0;i<out.length;i++){
   const d=out[i]
   d.xf.push(+(i===0),Math.log1p(i),d.score-out[0].score)
   if(i===0)d.score+=.6
 }
 return out
}
function appearance(d,p,W,H){
 const g=[]
 for(let j=0;j<16;j++){
  const a=[]
  for(let i=0;i<10;i++){
   const q=[0,0,0]
   for(let v=0;v<2;v++)for(let u=0;u<2;u++){
    const x=Math.min(W-1,Math.max(0,Math.floor(d.cx+d.w*(i+u*.5-4.75)/6)))
    const y=Math.min(H-1,Math.max(0,Math.floor(d.y+d.h*(j+v*.5-1.75)/12)))
    const k=(x+y*W)*4
    for(let c=0;c<3;c++)q[c]+=p[k+c]*.25
   }
   a.push(q)
  }
  g.push(a)
 }
 function dist(a,b){return Math.log1p((Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])+Math.abs(a[2]-b[2]))/60)}
 for(let k=0;k<4;k++){
  let mirror=0,inner=0,outer=0,edge=0,tex=0,red=0
  for(let j=k*3+2;j<k*3+5;j++){
   let a=g[j]
   mirror+=dist(a[3],a[6])+dist(a[4],a[5])
   inner+=dist(a[0],a[4])+dist(a[5],a[9])
   outer+=dist(a[0],a[9])
   edge+=dist(a[1],a[2])+dist(a[7],a[8])
   tex+=dist(a[4],g[j+1][4])+dist(a[5],g[j+1][5])
   red+=a[4][0]+a[5][0]-a[4][2]-a[5][2]
  }
  d.xf.push(mirror/3,inner/3,outer/1.5,edge/3,tex/3,red/240)
 }
 return d.xf
}
// 2 x (108 signed int4 weights + three half precision calibration values).
class PostHead {
 constructor(bytes,threshold=.8){
  if(![120,240,300].includes(bytes.length))throw Error('Invalid post weights')
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
  function half(k){
   const a=v.getUint16(k,true),e=(a>>10)&31,m=a&1023
   return (a&32768?-1:1)*(e?2**(e-15)*(1+m/1024):m*2**-24)
  }
  this.units=[]
  this.threshold=threshold
  for(let offset=0;offset<bytes.length;offset+=60){
   const w=new Int8Array(108)
   for(let i=0;i<108;i++){
    const z=(bytes[offset+(i>>1)]>>(4*(i&1)))&15
    w[i]=z>=8?z-16:z
   }
   this.units.push({w,scale:half(offset+54),bias:half(offset+56),out:half(offset+58)})
  }
 }
 predict(x){
  let value=0
  for(let m of this.units){
   let s=0
   for(let j=0;j<108;j++)s+=m.w[j]*x[j]
   value+=Math.tanh(s*m.scale+m.bias)*m.out
  }
  return value
 }
 detect(raw,p,W,H,limit=.7){
  const out=[]
  for(let d of cluster(raw,W,H)){
   const score=this.predict(appearance(d,p,W,H))+.7-this.threshold
   if(score>=limit)out.push({x:d.x,y:d.y,w:d.w,h:d.h,score,pad:d.xf[65]<Math.LN2?d.w/32:0,label:'person'})
  }
  return out.sort((a,b)=>b.score-a.score)
 }
}
// Symmetric HOG at a refined candidate, plus transverse color contrasts.
function patchDescriptor(p,W,H,b){
 const dims=5,U=10,V=16,w=U*dims,h=V*dims,n=U*V,g=new Float32Array(w*h*3)
 const x=b.x+b.w*.5,s=b.h/12,t=s/5
 const x0=x-5*s,y0=b.y-2*s
 for(let y=0,k=0;y<h;y++)for(let i=0;i<w;i++){
  const j=4*(Math.min(H-1,Math.max(0,Math.floor(y0+t*(y+.5))))*W+Math.min(W-1,Math.max(0,Math.floor(x0+t*(i+.5)))))
  g[k++]=p[j];g[k++]=p[j+1];g[k++]=p[j+2]
 }
 const hist=new Float32Array(n*8),spectra=new Float32Array(n*3)
 for(let y=2;y<h-3;y++)for(let i=2;i<w-3;i++){
  let z=3*(y*w+i),mag=0,dx=0,dy=0
  for(let c=0;c<3;c++){
   const a=g[z+c+3]-g[z+c-3],d=g[z+c+3*w]-g[z+c-3*w],m=a*a+d*d
   if(m>mag){mag=m;dx=a;dy=d}
  }
  mag=Math.sqrt(mag)
  const angle=Math.atan2(dy,dx)*8/Math.PI+8,bin=angle|0,f=angle-bin
  const xx=(i-2)/dims,yy=(y-2)/dims,u=xx|0,v=yy|0,px=xx-u,py=yy-v
  for(let z1=0;z1<2;z1++)for(let z2=0;z2<2;z2++){
   const j=(v+z1)*U+u+z2,q=(z1?py:1-py)*(z2?px:1-px)
   hist[j*8+(bin&7)]+=q*mag*(1-f)
   hist[j*8+((bin+1)&7)]+=q*mag*f
   for(let c=0;c<3;c++)spectra[3*j+c]+=q*g[z+c]/25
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
// 3 little-endian halfs (scale, gain, intercept), threshold+128 and strength.
function patchVector(p,w,h,d){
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
  this.strength=bytes[off+119]/100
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
 const X=mask.features(p)
 let count=0,sum=0
 for(let i=0;i<2048;i++){
   if(Math.abs(mask.P[i])>=1)continue
   let s=0
   for(let j=0;j<68;j++)s+=mask.W[j]*X[i*68+j]
   if(mask.hidden)for(let k=0;k<12;k++){
      let t=0
      for(let j=0;j<68;j++)t+=mask.hidden[k*68+j]*X[i*68+j]
      s+=mask.out[k]*Math.tanh(t)
   }
   count++;sum+=Math.abs(s)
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
// Use in the scope of cluster(), iou(), appearance() and contourEvidence().
// v7 single() can call: return voteRank(this,raw,p,w,h,limit)
// No weight changes. A slow and a fast option share the same geometry.
function voteRank(net,raw,p,W,H,limit=.7,fast=false) {
 const head=net.head,mask=net.mask,sorted=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const scored=[]
 for(let d of cluster(sorted,W,H)){
   let q=0
   for(const shift of fast?[0]:[0,.03,-.03]){
     const b={...d,y:d.y+d.h*shift,cy:d.cy+d.h*shift,xf:d.xf.slice()}
     q+=head.score(p,W,H,b,head.predict(appearance(b,p,W,H)))
   }
   q/=fast?1:3
   const extra=.5*(Math.max(0,.4-d.cy/H)+Math.max(0,.3-d.h/H))
   let score=q+.7-head.threshold+extra
   if(score<limit-.5)continue
   const e=contourEvidence(mask,p,W,H,d)
   score+=Math.max(-.5,Math.min(.5,net.strength*Math.log(Math.max(1e-10,e)/72)))
   if(score<limit)continue
   let x=0,y=0,w=0,h=0,sum=0
   for(let b of sorted){
     const ov=iou(d,b)
     if(ov<=.6)continue
     const weight=ov*Math.exp(2*b.score)
     x+=weight*b.x;y+=weight*b.y;w+=weight*b.w;h+=weight*b.h;sum+=weight
   }
   if(sum>0){x/=sum;y/=sum;w/=sum;h/=sum}
   else{x=d.x;y=d.y;w=d.w;h=d.h}
   const pad=d.xf[65]<Math.LN2?w/32:0
   scored.push({x:x-pad,y:y-.025*h,w:w+2*pad,h:h*1.03,score,label:'person'})
 }
 const keep=[]
 for(const d of scored.sort((a,b)=>b.score-a.score)){
   let cost=0
   for(const e of keep)cost+=Math.max(0,(iou(e,d)-.15)*5)
   const score=d.score-.5*Math.min(1,cost)
   if(score>=limit)keep.push({...d,score})
 }
 return keep.sort((a,b)=>b.score-a.score)
}
// Soft geometric support from other nearby detections of comparable apparent size.
function peers(boxes,gain,scale){
 const a=boxes.map(d=>{
   const x=d.x+d.w*.5,y=d.y+d.h*.5
   let best=0
   for(let e of boxes){
    if(d===e||e.score<0||iou(d,e)>.15)continue
    let z=Math.max(e.h,d.h)
    const dx=(x-e.x-e.w*.5)/z,dy=(y-e.y-e.h*.5)/z,r=Math.log(d.h/e.h)
    const affinity=Math.exp(-.3*dx*dx-8*dy*dy-3*r*r)
    const q=affinity/(1+Math.exp(1.5-1.5*e.score))
    best=Math.max(best,q)
   }
   return {...d,score:d.score+gain*best+scale*Math.min(1,Math.max(-1,Math.log(160/d.h)))}
 })
 return a.sort((a,b)=>b.score-a.score)
}
// Match detections from different grid phases. A single phase gets at most one vote.
function fuse(views,overlap=.45,weight=.5,floor=-1.7){
 const all=views.flatMap((a,i)=>a.map(b=>({...b,i}))).sort((a,b)=>b.score-a.score)
 let out=[]
 while(all.length){
   const seed=all[0],v=new Map()
   for(let b of all)if(!v.has(b.i)&&iou(b,seed)>=overlap)v.set(b.i,b)
   for(let j=all.length-1;j>=0;j--)if(v.get(all[j].i)===all[j])all.splice(j,1)
   let sum=0,x=0,y=0,w=0,h=0,score=0
   for(let b of v.values()){
     let t=Math.exp(weight*(b.score-seed.score))
     sum+=t;x+=t*b.x;y+=t*b.y;w+=t*b.w;h+=t*b.h;score+=b.score
   }
   out.push({x:x/sum,y:y/sum,w:w/sum,h:h/sum,score:(score+(views.length-v.size)*floor)/views.length,label:'person'})
 }
 return out.sort((a,b)=>b.score-a.score)
}
const phases=[[1,0,0],[1/Math.sqrt(1.18),.5,-.5],[1.18**-.25,-.5,.25],[1.18**.25,.25,.5]]
// Convert regressions relative to the anchor and keep the strongest hypotheses per level.
function cells(z,U,s,ox=0,oy=0,stretch=1) {
 const a=[]
 for(let i=0,k=0;i<z.length;i+=5,k++){
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,z[i+4]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(1.35,z[i+3]))/2.25)*stretch
  const x=s*(k%(U-8)+1.5+ox+z[i+1])*stretch
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s,k})
 }
 const selected=a.sort((a,b)=>b.score-a.score).slice(0,60)
 for(let b of selected)b.f=z.fm.slice(b.k*12,b.k*12+12)
 return selected
}
class BodyDetector{
 constructor(bytes,mask){
  const {raw,length}=expandDetector(bytes)
  if(bytes.length>2298)throw Error('Model exceeds size limit')
  this.net=new GridNet(raw)
  const post=bytes.subarray(length)
  if(post.length===247||post.length===367){
   this.mix=post.subarray(-7)
   if(this.mix[0]<2||this.mix[0]>4||this.mix[1]<1||this.mix[1]>100)throw Error('Invalid grid parameters')
  }
  this.head=new PatchHead(this.mix?post.subarray(0,-7):post)
  this.mask=mask
  this.strength=this.head.strength
 }
 raw(p,w,h,minH=64,step=1.18,flip=true,[factor,ox,oy]=[1,0,0]){
  const f=integral(p,w,h),raw=[]
  for(let s=minH*1.125/12*factor;s<h/9.6;s*=step){
    const g=layer(f,w,h,s,p,ox,oy)
    if(g.U<9||g.V<15)continue
    raw.push(...cells(this.net.run(g,flip),g.U,s,ox,oy))
  }
  return raw
 }
 detect(p,w,h,limit=.7,minH=64){
  if(!this.mix)return this.single(p,w,h,limit,minH)
  const [n,overlap,weight,floor,cut,gain,scale]=this.mix
  const views=phases.slice(0,n).map(phase=>this.single(p,w,h,-1.7,minH,phase))
  return peers(fuse(views,overlap/100,weight/100,-floor/100),gain/100,(scale-128)/100).map(b=>({...b,score:b.score-(cut-100)/100+.7})).filter(b=>b.score>=limit)
 }
 single(p,w,h,limit,minH,phase){
  const raw=this.raw(p,w,h,minH,1.18,true,phase)
  return voteRank(this,raw,p,w,h,limit)
 }
}

// Four views share one detector. Transform the center of each upright box
// back to image coordinates before pooling confidence and position.
function fourViews(det,p,w,h,minHeight,params) {
 const run=(img,phase,rotated=false)=>det.single(img,w,h,-1.7,minHeight,
  rotated&&phase===1?[1.18**-.5,.5,-.5]:phases[phase])
 const views=[run(p,params[13])]
 for(let i=0;i<3;i++){
  const angle=[1,-1,0][i]*params[12]/1000,sin=Math.sin(angle),cos=Math.cos(angle)
  const px=(a,b)=>(a-w/2)*cos+(b-h/2)*sin+w/2
  const py=(a,b)=>-(a-w/2)*sin+(b-h/2)*cos+h/2
  const buf=new Uint8Array(p.length)
  for(let y=0,j=0;y<h;y++)for(let x=0;x<w;x++,j+=4){
   const a=Math.max(0,Math.min(w-1,px(x+.5,y+.5)-.5)),b=Math.max(0,Math.min(h-1,py(x+.5,y+.5)-.5))
   const l=a|0,t=b|0,r=Math.min(w-1,l+1),v=Math.min(h-1,t+1),dx=a-l,dy=b-t
   for(let c=0;c<3;c++){
    const z=(1-dy)*((1-dx)*p[4*(w*t+l)+c]+dx*p[4*(w*t+r)+c])+dy*((1-dx)*p[4*(w*v+l)+c]+dx*p[4*(w*v+r)+c])
    buf[j+c]=Math.round(i===2?255*Math.sqrt(z/255):z)
   }
   buf[j+3]=255
  }
  views.push(run(buf,params[14+i],true).map(d=>{
   const x=d.x+d.w/2,y=d.y+d.h/2
   return {...d,x:px(x,y)-d.w/2,y:py(x,y)-d.h/2}
  }))
 }
 return views
}

// The best proposal in each view contributes at most once per group.
// Absent views contribute zero to the root mean square.
function combineViews(views,W,H,limit,params) {
 const [vote,temp,offset,cut,height,low,iso,overlap,ref,dist,span,nms]=params
 let pool=views.flatMap((v,i)=>v.map(d=>({...d,i}))).sort((a,b)=>b.score-a.score)
 const groups=[]
 while(pool.length){
  const seed=pool[0],votes=new Map([[seed.i,seed]])
  for(const q of pool)if(!votes.has(q.i)&&iou(seed,q)>=vote/100)votes.set(q.i,q)
  pool=pool.filter(q=>votes.get(q.i)!==q)
  let x=0,y=0,w=0,h=0,sum=0,sq=0
  for(const q of votes.values()){
   const a=Math.exp(temp/100*(q.score-seed.score))
   x+=a*q.x;y+=a*q.y;w+=a*q.w;h+=a*q.h;sum+=a
   sq+=Math.max(0,q.score+offset/100)**2
  }
  x/=sum;y/=sum;w/=sum;h/=sum
  const edge=Math.abs((x+w/2)/W-.5)
  w=Math.min(W,x+w)-Math.max(x,0);h=Math.min(H,y+h)-Math.max(y,0)
  if(w<1||h<1)continue
  groups.push({x:Math.max(x,0),y:Math.max(y,0),w,h,edge,rms:Math.sqrt(sq/views.length)})
 }
 const out=[]
 for(const d of groups){
  let support=-Infinity
  for(const e of groups){
   if(e===d||iou(e,d)>overlap/100)continue
   support=Math.max(support,e.rms-ref/100-dist/100*Math.log(e.h/d.h)**2)
  }
  const score=d.rms-cut/100-params[17]/100*d.edge-low/100*Math.max(0,Math.log(height/d.h))
   -iso/100*Math.max(0,Math.min(1,.5-100*support/span))+.7
  if(score>=limit)out.push({x:d.x,y:d.y,w:d.w,h:d.h,label:'person',score})
 }
 const keep=[]
 for(const q of out.sort((a,b)=>b.score-a.score))if(!keep.some(b=>iou(q,b)>nms/100))keep.push(q)
 return keep
}

class MultiViewDetector extends BodyDetector {
 constructor(bytes,mask){
  if(bytes.length!==2265)throw Error('Expected a v9 detector')
  super(bytes.subarray(0,-18),mask)
  const a=this.params=bytes.slice(-18)
  if(!a[0]||a[0]>100||!a[10]||a[11]>100||a.slice(13,17).some(k=>k>=phases.length))
    throw Error('Invalid view settings')
 }
 detect(p,w,h,limit=.7,minHeight=64){
  if(!Number.isFinite(minHeight)||minHeight<24)throw Error('Invalid minimum height')
  return combineViews(fourViews(this,p,w,h,minHeight,this.params),w,h,limit,this.params)
 }
}

// First seven signed coefficients, signed bias, divisor, penalties, then mask geometry.
// Pass the 32x64 sampled RGBA and final smoothed logits from HumanMask.predict.
function maskFeatures(p,r,params) {
 const [soft,head,core,side,waist,rows,step,distance,offset,smooth]=params.subarray(11)
 const grad=(i,j)=>(Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2]))/distance
 const gray=i=>(p[4*i]+p[4*i+1]+p[4*i+2])/765
 let gx=0,gy=0,dir=0,abs=0,upper=0,center=0,border=0,hips=0,corr=0,power=0
 for(let x=0;x<32;x++){
  let line=0
  const a=Math.abs(x-15.5)
  for(let y=0;y<64;y++){
   const i=32*y+x,dx=x?grad(i,i-1):0,dy=y?grad(i,i-32):0
   gx+=dx;gy+=dy
   if(x){
    const d=gray(i)-gray(i-1)
    line+=d;abs+=Math.abs(d);power+=dx*dx
    if(y>=step)corr+=dx*grad(i-step*32,i-step*32-1)
   }
   if(y<head){
    const v=1/(1+Math.exp(-(r[i]+offset)/soft))
    if(a<core)center+=v
    if(a>side)border+=v
    upper+=a<8?dy:-dy
   }
   if(y>=waist&&y<waist+rows&&a<core)hips+=1/(1+Math.exp(-(r[i]+offset)/soft))
  }
  dir+=Math.abs(line)
 }
 return [(gx+smooth)/(gy+smooth),dir/(abs+1),
  center/(head*2*core)-border/(head*2*(16-side)),
  upper/(head*16),hips/(rows*2*core),corr/(power+.01)]
}
function maskAdjustment(p,r,params,heightRatio){
 const weights=new Int8Array(params.buffer,params.byteOffset,8)
 const values=maskFeatures(p,r,params).concat(heightRatio)
 const score=values.reduce((s,v,i)=>s+v*weights[i],weights[7])
 return Math.max(-params[9]/100,Math.min(params[10]/100,score/params[8]))
}
// In a crowd, recover borderline detections near a person of comparable
// height. Always use the original scores to avoid cascades and order effects.
class EvidenceDetector extends MultiViewDetector {
 constructor(bytes,mask){
  super(bytes.subarray(0,-27),mask)
  this.calibration=bytes.slice(-27,-6)
  this.crowd=bytes.slice(-6)
  if(!this.calibration[8] || this.calibration[10] || !this.crowd[0])throw Error('Invalid calibration')
 }
 detect(p,w,h,limit=.7,minHeight=64){
  const [count,ref,overlap,center,scale,gain]=this.crowd
  const params=this.calibration
  const boxes=super.detect(p,w,h,Math.min(limit-gain/100,ref/100),minHeight)
  const kept=[]
  for(const b of boxes){
   const peers=boxes.filter(e=>e!==b && e.score>=ref/100 && iou(b,e)<overlap/100)
   const support=peers.length>=count && peers.some(e=>
    Math.abs(b.y+.5*b.h-e.y-.5*e.h)<center/100*b.h && Math.abs(Math.log(e.h/b.h))<scale/100)
   const cut=limit-(support?gain/100:0)
   if(b.score<cut)continue
   let score=b.score+limit-cut
   if(b.score<cut+params[9]/100){
    const patch=this.mask.predict(p,w,h,b,true)
    score+=maskAdjustment(patch.p,patch.r,params,b.h/h)
   }
   if(score>=limit)kept.push({...b,score})
  }
  return kept.sort((a,b)=>b.score-a.score)
 }
}

// Spatial prior and pixel classifier packed into 66 independently chosen byte seeds.
class HumanMask {
  constructor(bytes){
    if(bytes.length!==66&&bytes.length!==496)throw Error('Expected 496 or 66 mask bytes')
    const a=[]
    for(let j=0;j<66;j++)for(let k=11;k<(j<32?14:13);k++)
      a.push(Number(BigInt.asIntN(64,BigInt(bytes[j])**BigInt(k))>>57n))
    this.W=a.slice(96)
    if(bytes.length===496){
      const expand=z=>[11,12].map(k=>Number(BigInt.asIntN(64,BigInt(z)**BigInt(k))>>57n))
      const units=Array.from(bytes.slice(66,474),expand).flat()
      this.hidden=Float32Array.from(units,(v,i)=>v/bytes[474+Math.floor(i/68)])
      const scale=new DataView(bytes.buffer,bytes.byteOffset).getFloat32(492,true)
      this.out=Float32Array.from(Array.from(bytes.slice(486,492),expand).flat(),v=>v*scale)
    }
    this.P=Float32Array.from({length:2048},(_,i)=>{
      const x=Math.max(0,Math.min(5,(Math.min(i%32,31-i%32)+.5)*6/16-.5))
      const y=Math.max(0,Math.min(15,((i>>5)+.5)/4-.5))
      const u=x|0,v=y|0,dx=x-u,dy=y-v
      const row=j=>a[j*6+u]*(1-dx)+a[j*6+Math.min(u+1,5)]*dx
      return (row(v)*(1-dy)+row(Math.min(15,v+1))*dy)/14
    })
  }
  features(p) {
    const n=2048,X=new Float32Array(n*68),P=this.P
    const diff=(i,j)=>Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2])
    const L=new Float32Array(n),U=new Float32Array(n)
    for(let i=0;i<n;i++){
      const x=i%32,y=i>>5,z=i*68,r=p[i*4],g=p[i*4+1],b=p[i*4+2]
      const gray=(r+g+b)/765,sat=(Math.max(r,g,b)-Math.min(r,g,b))/128
      const l=L[i]=x?diff(i,i-1):0,u=U[i]=y?diff(i,i-32):0
      X[z]=1;X[z+1]=P[i];X[z+2]=Math.abs(x-15.5)/16;X[z+3]=y/64
      X[z+4]=gray;X[z+5]=sat;X[z+6]=(r-g)/100;X[z+7]=(b-g)/100
      X[z+8]=gray*P[i];X[z+9]=sat*P[i];X[z+10]=l/300;X[z+11]=u/300
      X[z+12]=l*P[i]/300;X[z+13]=u*P[i]/300;X[z+14]=+(y<12);X[z+15]=+(y>=40)
    }
    // Horizontal intervening contours, similar-color references and boundary evidence.
    for(let y=0;y<64;y++)for(let step of [1,-1]){
      const from=32*y+(step<0?31:0)
      let hi=0,total=0
      for(let k=0;k<32;k++){
        const j=from+k*step,z=j*68+16+(k<16?0:6),d=k?diff(j,j-step):0
        hi=Math.max(hi,d);total+=d
        let ds=1000
        for(let s=0;s<4;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300
        X[z+3]=Math.exp(-ds/50);X[z+4]=Math.exp(-hi/90)
        X[z+5]=P[j]*Math.exp(-ds/60)
      }
      hi=total=0
      for(let k=15;k>=0;k--){
        let j=from+k*step,z=j*68+28,d=k<15?diff(j,j+step):0
        hi=Math.max(hi,d);total+=d
        let ds=1000
        for(let s=12;s<20;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300;X[z+3]=Math.exp(-ds/50)
      }
    }
    // Raster-sweep geodesics. High image gradients make paths expensive.
    for(let k=0;k<4;k++){
      const A=new Float32Array(n),B=new Float32Array(n)
      const smooth=k%2===0
      for(let i=0;i<n;i++){
        const x=Math.abs(i%32-15.5)
        A[i]=(k<2?x>13:P[i]<-1.5)?0:1e5
        B[i]=(k<2?x<3:P[i]>1.5)?0:1e5
      }
      for(let t=0;t<4;t++){
        const d=t%2===0?1:-1
        for(let i=d>0?0:n-1;i>=0&&i<n;i+=d){
          if((d>0?i%32:31-i%32)>0){
            const j=i-d,v=L[d>0?i:j],w=smooth?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
          }
          const j=i-32*d
          if(j>=0&&j<n){
            const v=U[d>0?i:j],w=smooth?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
          }
        }
      }
      for(let i=0;i<n;i++){
        const z=i*68+32+k*4
        X[z]=Math.log1p(A[i]/80);X[z+1]=Math.log1p(B[i]/80)
        X[z+2]=(A[i]-B[i])/(A[i]+B[i]+30)
        X[z+3]=Math.exp(-A[i]/120)-Math.exp(-B[i]/120)
      }
    }
    // Sample foreground and background colors from the learned prior.
    const key=new Int32Array(n)
    for(let k=0;k<5;k++){
      const shift=[6,5,4,5,4][k],local=k>2,size=1<<(8-shift)
      const bins=size**3,F=new Float32Array(bins*(local?4:1)),G=new Float32Array(F.length)
      for(let i=0;i<n;i++){
        const j=key[i]=((p[4*i]>>shift)*size+(p[4*i+1]>>shift))*size+(p[4*i+2]>>shift)+(local?(i>>9)*bins:0)
        if(P[i]>0)F[j]+=Math.min(1,P[i]/2);else G[j]+=Math.min(1,-P[i]/2)
      }
      for(let i=0;i<n;i++){
        const z=i*68+48+k*4,j=key[i],a=F[j],b=G[j]
        X[z]=Math.log1p(a);X[z+1]=Math.log1p(b)
        X[z+2]=(a-b)/(a+b+3);X[z+3]=(a-b)/(a+b+3)*P[i]
      }
    }
    return X
  }
  predict(rgba,w,h,box,raw=false){
    const p=new Uint8Array(8192),n=2048
    for(let i=0;i<n;i++){
      const x=Math.max(0,Math.min(w-1,Math.floor(box.x+(i%32+.5)*box.w/32)))
      const y=Math.max(0,Math.min(h-1,Math.floor(box.y+((i>>5)+.5)*box.h/64)))
      const j=(y*w+x)*4
      p[i*4]=rgba[j];p[i*4+1]=rgba[j+1];p[i*4+2]=rgba[j+2]
    }
    const X=this.features(p),A=new Float32Array(n),result=new Uint8Array(n)
    for(let i=0;i<n;i++){
      let s=0;for(let j=0;j<68;j++)s+=this.W[j]*X[i*68+j]
      if(this.hidden)for(let k=0;k<12;k++){
        let t=0
        for(let j=0;j<68;j++)t+=this.hidden[k*68+j]*X[i*68+j]
        s+=this.out[k]*Math.tanh(t)
      }
      A[i]=s
    }
    // Two color-aware message passes favor neighboring pixels across weak edges.
    let r=A.slice(),b=new Float32Array(n)
    for(let t=0;t<2;t++){
      for(let i=0;i<n;i++){
        let v=0,m=0
        const x=i%32,y=i>>5
        for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
          if(!dy&&!dx||y+dy<0||y+dy>63||x+dx<0||x+dx>31)continue
          const j=i+dy*32+dx
          const e=Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2])
          const w=1/(1+(e/65)**2)/(dy*dy+dx*dx)
          v+=w*r[j]/(40+Math.abs(r[j]))
          m+=w
        }
        b[i]=A[i]+190*v/(m+2)
      }
      const tmp=r;r=b;b=tmp
    }
    if(raw)return {p,r}
    for(let i=0;i<n;i++)result[i]=+(r[i]>-20)
    return result
  }
}

// Side-view cars, 12 x 4 HOG cells, shared left/right filters.
class CarDetector {
  constructor(bytes){
    const w=this.w=new Float32Array(768)
    for(let j=0;j<384;j++){
      const k=j%16,x=(j>>4)%6,y=j/96|0
      const a=BigInt(bytes[j>>1])**BigInt(14+(j&1))
      const v=Number(BigInt.asIntN(64,a)>>57n)
      w[y*192+x*16+k]=w[y*192+(11-x)*16+((8-k)&15)]=v
    }
    const b=new DataView(bytes.buffer,bytes.byteOffset)
    this.bias=b.getFloat32(192,true)
    this.scale=b.getFloat32(196,true)
  }
  // Normalized histograms over 8 x 8 cells on a 4px grid.
  static hog(g,W,H){
    const C=W>>2,R=H>>2, S=C*16
    const a=new Float32Array(S*R),f=new Float32Array(S*R)
    for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){
      const i=y*W+x,u=g[i+1]-g[i-1],v=g[i+W]-g[i-W]
      const m=Math.sqrt(u*u+v*v)
      if(m<1)continue
      const d=Math.atan2(v,u)*(8/Math.PI)+16,j=d|0,t=d-j,p=(y>>2)*S+(x>>2)*16
      a[p+(j&15)]+=m*(1-t)
      a[p+((j+1)&15)]+=m*t
    }
    for(let y=0;y<R-1;y++)for(let x=0;x<C-1;x++){
      const p=y*S+x*16
      let s=14400
      for(let j=p;j<p+16;j++){
        const z=f[j]=a[j]+a[j+16]+a[j+S]+a[j+S+16]
        s+=z*z
      }
      s=1/Math.sqrt(s)
      for(let j=p;j<p+16;j++)f[j]=Math.min(.55,f[j]*s)
    }
    return f
  }
  static sample(g,w,h,W,H,r,dx,dy){
    const t=new Float32Array(W*H)
    for(let y=0;y<H;y++){
      const Y=Math.min(h-1.001,Math.max(0,dy+y*r)),p=(Y|0)*w,v=Y-(Y|0)
      for(let x=0;x<W;x++){
        const X=Math.min(w-1.001,Math.max(0,dx+x*r)),j=p+(X|0),u=X-(X|0)
        t[y*W+x]=(g[j]*(1-u)+g[j+1]*u)*(1-v)+(g[j+w]*(1-u)+g[j+w+1]*u)*v
      }
    }
    return t
  }
  detect(image,width,height,threshold=0){
    const g=new Float32Array(width*height), candidates=[]
    for(let i=0;i<g.length;i++)g[i]=.299*image[4*i]+.587*image[4*i+1]+.114*image[4*i+2]
    for(let r=Math.max(.56,width/900);r*82<=width&&r*36<=height;r*=1.16){
      const W=4*Math.ceil(width/r/4)+32,H=4*Math.ceil(height/r/4)+8,S=4*W
      const f=CarDetector.hog(CarDetector.sample(g,width,height,W,H,r,-16*r,-4*r),W,H)
      for(let y=4;y+36<=H;y+=4)for(let x=0;x+96<=W;x+=4){
        let z=0,i=0
        for(let Y=y;Y<y+32;Y+=8)for(let X=x;X<x+96;X+=8){
          const start=Y*W+X*4
          for(let j=start;j<start+16;j++)z+=f[j]*this.w[i++]
        }
        const score=(z-this.bias)*this.scale
        if(score>=threshold)candidates.push({x:(x-18)*r,y:(y-8)*r,w:100*r,h:40*r,label:'car',score})
      }
    }
    const out=[]
    for(const d of candidates.sort((p,q)=>q.score-p.score)){
      const overlap=t=>{
        const w=Math.max(0,Math.min(d.x+d.w,t.x+t.w)-Math.max(d.x,t.x))
        const h=Math.max(0,Math.min(d.y+d.h,t.y+t.h)-Math.max(d.y,t.y))
        return w*h>.33*(d.w*d.h+t.w*t.h-w*h)
      }
      if(!out.some(overlap))out.push(d)
    }
    return out
  }
}

// Aligned portrait benchmark only. This predicts a dataset annotation, not identity.
class Portrait {
  constructor(bytes) {
    const a = Uint8Array.from(bytes), [k, hi, lo, up] = a;
    if (![2,3,4].includes(k) || hi>1 || (a.length-4)*k!==(hi?288:192))
      throw Error("Invalid portrait model");
    this.n=hi?16:8;
    this.bias=(lo|up<<8)<<16>>16;
    this.w=[];
    for (const s of a.subarray(4)) for (let i=0;i<k;i++)
      this.w.push(Number(BigInt.asIntN(64,BigInt(s+33)**BigInt(14+i))>>57n));
  }
  predict(rgba,w,h) {
    if (!(w>0 && h>0 && rgba.length===4*w*h)) throw Error("Invalid RGBA");
    const maps=[this.n,8,8,8,8,8,8].map(n=>new Float64Array(n*n));
    const Y=new Float64Array(4096);
    const ix=Array.from({length:256},(_,i)=>Math.floor((2*i+1)*w/512));
    for (let y=0;y<64;y++) for (let x=0;x<64;x++) {
      let r=0,g=0,b=0;
      for (let t=y*4;t<y*4+4;t++){
        const row=Math.floor((2*t+1)*h/512)*w;
        for(let s=x*4;s<x*4+4;s++){
          const j=(row+ix[s])*4;
          r+=rgba[j];g+=rgba[j+1];b+=rgba[j+2];
        }
      }
      r/=16;g/=16;b/=16;
      const k=(y>>3)*8+(x>>3), z=64/this.n;
      const l=Y[y*64+x]=(r+g+b)/3;
      maps[0][Math.floor(y/z)*this.n+Math.floor(x/z)]+=l/(z*z);
      maps[1][k]+=(r-g)/64;
      maps[2][k]+=(b-g)/64;
      maps[3][k]+=(Math.max(r,g,b)-Math.min(r,g,b))/64;
    }
    for(let y=0;y<64;y++) for(let x=0;x<64;x++) {
      const i=y*64+x,k=(y>>3)*8+(x>>3);
      const dx=Math.abs(Y[x===63?i:i+1]-Y[x===0?i:i-1])/(x&&x<63?2:1);
      const dy=Math.abs(Y[y===63?i:i+64]-Y[y===0?i:i-64])/(y&&y<63?2:1);
      maps[4][k]+=Math.hypot(dx,dy)/64;
      maps[5][k]+=dx/64;
      maps[6][k]+=dy/64;
    }
    for(let i=0;i<64;i++) {
      maps[4][i]=Math.log1p(maps[4][i]);
      maps[5][i]=Math.log1p(maps[5][i])-Math.log1p(maps[6][i]);
    }
    let index=0,score=this.bias;
    for(let t=0;t<6;t++){
      const m=maps[t], n=t?8:this.n;
      const mean=m.reduce((a,b)=>a+b,0)/m.length;
      const scale=Math.sqrt(m.reduce((a,b)=>a+(b-mean)**2,0)/m.length)+(t>=4?.1:1);
      for(let y=0;y<n;y++) for(let x=0;x<n/2;x++){
        const v=(m[y*n+x]+m[y*n+n-1-x]-2*mean)*8/scale;
        score+=this.w[index++]*Math.floor(v+.500000001);
      }
    }
    return score;
  }
}

class Tracker {
  constructor(){ this.reset() }
  reset(){ this.a=[]; this.next=1; this.time=-Infinity }
  update(detections,time){
    if(time<this.time)this.reset()
    this.time=time
    const a=this.a=this.a.filter(t=>time-t.time<=1)
    const points=detections.map(d=>[d.x+d.w/2,d.y+d.h/2])
    const costs=detections.map(({w,h,label},i)=>a.map(t=>{
      if(t.label!==label)return 1
      const dt=time-t.time, W=w+t.w||1, H=h+t.h||1
      const x=(points[i][0]-t.x-t.vx*dt)/W
      const y=(points[i][1]-t.y-t.vy*dt)/H
      const scale=((w-t.w)/W)**2+((h-t.h)/H)**2
      return Math.min(1,(6*x*x+10*y*y)/(1+dt*3)+3*scale+dt*.16)
    }))
    // Minimum-cost assignment. Each row can also take a dummy column at cost 1.
    const n=detections.length, m=a.length+n, zero=()=>Array(m+1).fill(0)
    const u=zero(),v=zero(),row=zero(),prev=zero(),match=[]
    for(let i=1;i<=n;i++){
      row[0]=i
      const used=zero(),best=zero().fill(Infinity)
      let j=0
      do{
        used[j]=1
        const r=row[j],c=costs[r-1]
        let delta=Infinity,k=0
        for(let l=1;l<=m;l++)if(!used[l]){
          const d=(c[l-1]??1)-u[r]-v[l]
          if(d<best[l]){best[l]=d;prev[l]=j}
          if(best[l]<delta){k=l;delta=best[l]}
        }
        for(let l=0;l<=m;l++){
          if(used[l]){u[row[l]]+=delta;v[l]-=delta}
          else best[l]-=delta
        }
        j=k
      }while(row[j])
      do{row[j]=row[prev[j]];j=prev[j]}while(j)
    }
    a.forEach((t,j)=>{
      const i=row[j+1]-1
      if(i>=0&&costs[i][j]<1)match[i]=t
    })
    return detections.map((d,i)=>{
      const [x,y]=points[i],t=match[i]||{id:this.next++,vx:0,vy:0,trail:[]}
      if(!match[i])a.push(t)
      const dt=time-t.time
      if(dt>0){
        const k=t.trail.length<2?1:.65
        t.vx+=k*((x-t.x)/dt-t.vx)
        t.vy+=k*((y-t.y)/dt-t.vy)
      }
      t.trail=t.trail.slice(dt===0?-20:-19,dt===0?-1:undefined).concat([[x,y]])
      Object.assign(t,{x,y,w:d.w,h:d.h,label:d.label,time})
      return {...d,id:t.id,trail:t.trail}
    })
  }
}

// All coordinates are in pixels, top left origin. Input is tightly packed RGBA.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||bytes.length>3070||bytes.length<1000)throw Error('Invalid TinyVision weights')
  this.mask=new HumanMask(bytes.subarray(-772,-276))
  this.person=new EvidenceDetector(bytes.subarray(0,-772),this.mask)
  this.car=new CarDetector(bytes.subarray(-276,-76))
  this.portrait=new Portrait(bytes.subarray(-76))
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,cars=false,masks=true,threshold=.7,minHeight=64,time=null}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  const a=people?this.person.detect(p,w,h,threshold,minHeight):[]
  if(masks)for(let b of a)b.mask=this.mask.predict(p,w,h,b)
  if(cars)a.push(...this.car.detect(p,w,h))
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
