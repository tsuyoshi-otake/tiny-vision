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
 const m=new Uint8Array(U*V*15)
 for(let i=U+1;i<U*(V-1)-1;i++){
  const b0=blk[i],b1=blk[i-1],b2=blk[i-U],b3=blk[i-U-1]
  for(let j=0;j<8;j++){
   const u=a[i*8+j]
   m[i*15+j]=Math.round(127*(Math.min(.25,u*b0)+Math.min(.25,u*b1)+Math.min(.25,u*b2)+Math.min(.25,u*b3)))
  }
 }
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
   m[k+8]=clip(34*Math.log1p(Math.sqrt(norm[i])/8))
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
 const offsets=new Int32Array(w)
 for(let i=0;i<w;i++)offsets[i]=4*Math.min(W-1,Math.max(0,Math.floor(x0+t*(i+.5))))
 for(let y=0,k=0;y<h;y++){
  const base=4*W*Math.min(H-1,Math.max(0,Math.floor(y0+t*(y+.5))))
  for(let i=0;i<w;i++){
   const j=base+offsets[i]
   g[k++]=p[j];g[k++]=p[j+1];g[k++]=p[j+2]
  }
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
   spectra[3*j]+=q*g[z]/25
   spectra[3*j+1]+=q*g[z+1]/25
   spectra[3*j+2]+=q*g[z+2]/25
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
// Use in the scope of cluster(), iou(), appearance() and contourEvidence().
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
// Reuse the same CNN and patch head at a different aspect ratio. Replicate
// the last row to allow anchors to extend below a cropped torso.
function wideView(net,p,w,h,minH,fast,settings){
 const [width,padding,minAnchor]=settings
 const W=Math.round(w*(width/100)),H=Math.floor(h*(1+padding/100))
 const start=Math.max(minAnchor/1.125,minH)
 if(W<3||start*1.125/12>=H/9.6)return []
 const a=new Uint8Array(4*W*H),xs=new Int32Array(W),frac=new Float64Array(W)
 for(let x=0;x<W;x++){
  const t=(x+.5)*w/W-.5
  xs[x]=t|0;frac[x]=t-xs[x]
 }
 for(let y=0,i=0;y<h;y++)for(let x=0;x<W;x++,i+=4){
  const j=(y*w+xs[x])*4,u=frac[x]
  for(let c=0;c<3;c++)a[i+c]=p[j+c]+(p[j+c+4]-p[j+c])*u+.5
  a[i+3]=255
 }
 for(let y=h;y<H;y++)a.copyWithin(4*W*y,4*W*(h-1),4*W*h)
 const raw=net.raw(a,W,H,start)
 const candidates=net.combine([voteRank(net,raw,a,W,H,-1.7,fast)],H,-Infinity)
 return candidates.map(e=>clipPerson(e,w,h,W/w)).filter(b=>b.h>0&&b.w>0)
}

function clipPerson(e,w,h,scale=1,pad=0){
 const x=Math.max(0,(e.x-pad)/scale),y=Math.max(0,e.y)
 return {...e,x,y,w:Math.min(w,(e.x+e.w+pad)/scale)-x,h:Math.min(h,e.y+e.h)-y}
}

// When a scene already has people, use a denser grid near the horizon.
// Cap the work on large inputs and reuse the luminance integral.
function farView(net,p,w,h,base,f,settings){
 if(!base.length)return []
 const [crop,areaLimit,areaRef,s1,s2,s3,maxScale,maxH,overlap,cut,center]=settings
 const area=w*h,scales=area<=areaLimit*10000?[s1/10,s2/10]:[s3/10*Math.max(1,Math.sqrt(area/(areaRef*10000)))]
 const raw=[]
 for(const s of scales){
  if(s>=maxScale/10)continue
  const g=layer(f,w,h,s,p,0,0,0,Math.ceil(h*(crop/100)/s)+4)
  if(g.U>=9&&g.V>=15)raw.push(...cells(net.net.run(g),g.U,s))
 }
 const small=voteRank(net,raw,p,w,h,-2,true)
 const ranked=peers(small.map(d=>({...d,far:true})).concat(base),1,0)
 const extra=[]
 for(const {far,...d} of ranked){
  if(!far||d.h>maxH||base.some(b=>iou(b,d)>=overlap/100))continue
  d.score-=cut/100+Math.abs((d.y+d.h*.5)/h-center/100)
  extra.push(d)
 }
 return extra
}

function coverage(net,p,w,h,normal,minH,fast,f,settings,views=[]){
 const wide=wideView(net,p,w,h,minH,fast,settings)
 const [rel,overlap,weight,cut,boost,pivot,penalty,weakCut,pad]=settings.subarray(3)
 // Use a fixed reference for cross-view support and suppression. Moving
 // the display threshold should only remove or restore the same boxes.
 const base=normal.filter(b=>b.score>=.7),extra=[]
 function rescore(b,other,gain,bias,cost){
  let support=-2
  for(const e of other)if(iou(b,e)>overlap/100)support=Math.max(support,e.score)
  return b.score+gain/100*support+boost/100*(b.h/h-pivot/100)+.7-bias/100-(base.length?0:cost/100)
 }
 for(const b of wide)if(b.h>=h*rel/100)
  extra.push({...b,score:rescore(b,normal,weight,cut,penalty)})
 for(const b of normal){
  if(b.score>=.7)continue
  const c=clipPerson(b,w,h)
  if(c.h<h*rel/100||c.w<=0)continue
  const score=rescore(c,wide,overlap,weakCut,penalty/2)
  if(score>b.score)extra.push({...clipPerson(c,w,h,1,c.w*pad/100),score})
 }
 if(minH<=64)extra.push(...farView(net,p,w,h,base,f,settings.subarray(12)))
 let kept=base.slice()
 for(const b of extra.sort((a,b)=>b.score-a.score))
  if(!kept.some(e=>iou(b,e)>overlap/100)&&!normal.some(e=>e.score>b.score&&iou(b,e)>overlap/100))kept.push(b)
 if(!fast&&minH<=64&&settings.length>23)kept=contextPeople(net,p,w,h,normal,wide,views,kept,settings.subarray(23))
 // Retain original weak hypotheses at lower thresholds unless replaced.
 const additions=kept.slice(base.length)
 for(const b of normal)if(b.score<.7&&!additions.some(e=>e.score>=b.score&&iou(b,e)>overlap/100))kept.push(b)
 return kept.sort((a,b)=>b.score-a.score)
}
// A second view near the horizon uses the original weights on a 2x image.
// Each source pixel is sampled exactly once at an even grid coordinate.
function zoomView(net,p,w,h,cfg){
 const [crop,s0,s1,s2,s3]=cfg
 const W=w*2,H=Math.floor(h*(crop/100))*2
 const a=new Uint8Array(W*H*4)
 for(let y=0;y<H;y++){
  const row=(y>>1)*w,bottom=Math.min(h-1,(y>>1)+1)*w
  for(let x=0,i=y*W*4;x<W;x++,i+=4){
   const k=x>>1,l=Math.min(w-1,k+(x&1))
   const u=4*(row+k),v=4*(row+l),d=y&1?4*(bottom-row):0
   for(let c=0;c<3;c++)a[i+c]=(p[u+c]+p[v+c]+p[u+d+c]+p[v+d+c]+2)>>2
   a[i+3]=255
  }
 }
 const f=integral(a,W,H),raw=[]
 for(const s of [s0/10,s1/10,s2/10,s3/10]){
  const g=layer(f,W,H,s,a,.5,-.5)
  if(g.U>=9&&g.V>=15)raw.push(...cells(net.net.run(g),g.U,s,.5,-.5))
 }
 return voteRank(net,raw,a,W,H,-2,true).map(d=>({...d,x:d.x/2,y:d.y/2,w:d.w/2,h:d.h/2}))
}

function localSupport(box,others,overlap,floor){
 let best=floor
 for(const b of others)if(iou(box,b)>overlap/100)best=Math.max(best,b.score)
 return best
}

function zoomPeople(net,p,w,h,normal,base,cfg,scans){
 const [minimum,area,height,dup,separate,overlap,peerGain,supportGain,cost]=cfg.subarray(5)
 if(base.length<minimum||w*h>area*10000)return []
 const candidates=zoomView(net,p,w,h,cfg)
 if(scans)scans.zoom=candidates
 const ranked=peers(candidates.map((b,i)=>({...b,index:i})).concat(base),1,0)
 const add=[]
 for(const {index,...b} of ranked){
  if(index===undefined||b.h>height||base.some(g=>iou(b,g)>dup/100))continue
  let peer=-2
  for(let j=0;j<candidates.length;j++)
   if(j!==index&&iou(b,candidates[j])<separate/100)peer=Math.max(peer,candidates[j].score)
  const support=localSupport(b,normal,overlap,-1)
  b.score+=peerGain/100*Math.min(3,peer)+supportGain/100*(support+1)-cost/100
  add.push(b)
 }
 return add
}

// Mirror the edge into a small margin so anchors can straddle the frame.
// Only return the visible intersection. The reflected pixels never enter
// the mask or tracker, and duplicate reflections are suppressed below.
function borderView(net,p,w,h,cfg){
 const [scale,side,top,bottom,anchor]=cfg,factor=scale/100
 const x0=Math.round(w*factor*side/100),y0=Math.round(h*factor*top/100)
 const W=2*x0+Math.round(w*factor),H=y0+Math.round(h*factor*(1+bottom/100))
 if(W<3||H<anchor)return []
 const a=new Uint8Array(W*H*4)
 function idx(t,n){
  t=t<0?-t-1:t>=n?2*n-1-t:t
  return Math.min(n-1,Math.max(0,t))
 }
 const xs=new Uint32Array(W)
 for(let x=0;x<W;x++)xs[x]=idx(Math.floor((x-x0+.5)/factor),w)*4
 for(let y=0,i=0;y<H;y++){
  const row=idx(Math.floor((y-y0+.5)/factor),h)*w*4
  for(let x=0;x<W;x++,i+=4){
   const j=row+xs[x]
   a[i]=p[j];a[i+1]=p[j+1];a[i+2]=p[j+2];a[i+3]=255
  }
 }
 const raw=net.raw(a,W,H,anchor)
 return net.combine([voteRank(net,raw,a,W,H,-2.8,true)],H,-Infinity).map(b=>({
  x:(b.x-x0)/factor,y:(b.y-y0)/factor,w:b.w/factor,h:b.h/factor,score:b.score,label:'person'
 }))
}

function borderPeople(net,p,w,h,normal,wide,base,cfg,scans){
 const [minH,minW,visibleH,visibleW,dup,margin,support,gain,cut,isolated]=cfg.subarray(5)
 const add=[]
 const boxes=borderView(net,p,w,h,cfg)
 if(scans)scans.border=boxes
 for(const full of boxes){
  const b=clipPerson(full,w,h)
  if(b.h<minH||b.w<minW||b.h<full.h*visibleH/100||b.w<full.w*visibleW/100)continue
  if(Math.min(b.x,b.y,w-b.x-b.w,h-b.y-b.h)>margin||base.some(o=>iou(o,b)>dup/100))continue
  const evidence=localSupport(b,normal,support,-2)+localSupport(b,wide,support,-2)+localSupport(b,base,3,0)
  b.score+=gain/100*evidence+.7-cut/100-(base.length?0:isolated/100)
  add.push(b)
 }
 return add
}

// A second person must have its own observations at both grid offsets.
// Compare feet and spacing, allowing for a shorter companion. A separate
// rule checks partially obscured candidates against the wide view.
function companions(normal,wide,views,base,w,h,cfg){
 const [overlap,strong,ratio,feet,left,right,agreement,boost,minAgree,gain,bias,dup,support]=cfg
 const add=[]
 if(views.length!==2||!base.length)return add
 for(const b of normal){
  if(b.score>=.7||base.some(e=>iou(e,b)>dup/100))continue
  const agreementAt=level=>views.every(v=>v.some(e=>iou(e,b)>=level/100))
  if(!agreementAt(minAgree))continue
  const pair=base.some(d=>{
   if(d.score<strong/100||iou(b,d)>overlap/100)return false
   const z=Math.max(b.h,d.h),dx=Math.abs(b.x+b.w/2-d.x-d.w/2)/z
   return Math.min(b.h,d.h)>=ratio/100*z&&Math.abs(b.y+b.h-d.y-d.h)<feet/100*z&&dx>=left/100&&dx<right/100
  })
  const candidate=clipPerson(b,w,h)
  if(candidate.w<=0||candidate.h<=0)continue
  let score=b.score+gain/100*localSupport(b,wide,support,-2)+bias/100+.7
  if(pair&&agreementAt(agreement))score=Math.max(score,b.score+boost/100)
  if(score>=.7)add.push({...candidate,score})
 }
 return add
}

function contextPeople(net,p,w,h,normal,wide,views,kept,cfg){
 const base=kept.filter(b=>b.score>=.7)
 const scans={zoom:[],border:[]}
 const extra=zoomPeople(net,p,w,h,normal,base,cfg,scans)
 const border=extra.length
 extra.push(...borderPeople(net,p,w,h,normal,wide,base,cfg.subarray(14),scans))
 const pair=extra.length
 extra.push(...companions(normal,wide,views,base,w,h,cfg.subarray(29)))
 const learned=cfg.subarray(42)
 if(learned.length)rankContext(extra,border,pair,normal,wide,views,base,p,w,h,learned.subarray(0,68))
 const accepted=[]
 for(const b of extra.sort((a,b)=>b.score-a.score)){
  if(b.score<.7||accepted.some(a=>iou(a,b)>cfg[8]/100))continue
  accepted.push(b)
 }
 if(learned.length){
  const ctx={p,w,h,normal,wide,views,base:base.concat(accepted).sort((a,b)=>b.score-a.score)}
  accepted.push(...recoverPeople(net,ctx,scans,learned.subarray(68,695),learned.subarray(695)))
 }
 return kept.filter(b=>b.score>=.7||!accepted.some(a=>iou(a,b)>cfg[8]/100)).concat(accepted)
}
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
// Rotate an anisotropic enlarged crop, then map box centres back to the
// original frame. Only the photo/paused path pays for this extra pass.
function detailView(net,p,w,h,config){
 const sx=config[0]/100,sy=config[1]/100,angle=config[2]/1000
 const W=Math.floor(w*sx),H=Math.floor(h*sy*(config[3]/100)),sn=Math.sin(angle),cs=Math.cos(angle)
 const a=new Uint8Array(4*W*H)
 for(let y=0,i=0;y<H;y++)for(let x=0;x<W;x++,i+=4){
  const u=(x+.5-W/2)/sx,v=(y+.5-H/2)/sy
  const px=Math.max(0,Math.min(w-1,w/2+cs*u+sn*v-.5)),py=Math.max(0,Math.min(h-1,H/(2*sy)-sn*u+cs*v-.5))
  const l=px|0,t=py|0,r=Math.min(w-1,l+1),d=Math.min(h-1,t+1)
  const fx=px-l,fy=py-t
  for(let c=0;c<3;c++){
   const v=(1-fy)*((1-fx)*p[4*(t*w+l)+c]+fx*p[4*(t*w+r)+c])+fy*((1-fx)*p[4*(d*w+l)+c]+fx*p[4*(d*w+r)+c])
   a[i+c]=Math.round(v)
  }
  a[i+3]=255
 }
 const raw=[],f=integral(a,W,H)
 for(let i=0;i<6;i++){
  const s=(config[4+i]+256*config[10+i])/20
  const g=layer(f,W,H,s,a,0,0)
  if(g.U>=9&&g.V>=15)raw.push(...cells(net.net.run(g),g.U,s))
 }
 return voteRank(net,raw,a,W,H,-config[16]/100,true).map(b=>{
  const u=(b.x+b.w/2-W/2)/sx,v=(b.y+b.h/2-H/2)/sy
  return {x:w/2+cs*u+sn*v-b.w/(2*sx),y:H/(2*sy)-sn*u+cs*v-b.h/(2*sy),w:b.w/sx,h:b.h/sy,score:b.score,label:'person'}
 })
}

function detailFeatures(p,w,h,b,kind,context){
 const {normal,wide,views,base}=context
 const x=extraFeatures(b,kind,normal,wide,views,base,p,w,h)
 x.push(+(kind===2),+(kind===3),+(kind===4))
 return x.concat(...patchDescriptor(p,w,h,b))
}

// Signed 8-bit weights. Geometry, orientations and colour contrasts have
// different ranges, so each block has its own floating-point scale.
function detailScore(X,weights){
 const d=new DataView(weights.buffer,weights.byteOffset,weights.byteLength)
 let z=d.getFloat32(623,true),i=0
 for(const [end,at] of [[51,611],[499,615],[611,619]]){
  let dot=0
  for(;i<end;i++)dot+=d.getInt8(i)*X[i]
  z+=dot*d.getFloat32(at,true)
 }
 return z
}

function detailSamples(ctx,scans,config,visit){
 const {p,w,h,normal,wide,base}=ctx
 const sources=[scans.detail,normal,wide,scans.border,scans.zoom]
 for(let k=0;k<sources.length;k++)for(const box of sources[k]){
  const b=clipPerson(box,w,h)
  if(b.w<config[17]||b.h<config[18]||b.h<box.h*(config[19]/100)||b.w<box.w*(config[20]/100))continue
  if((k>0&&box.score< -config[21]/100)||base.some(e=>iou(b,e)>config[22]/100))continue
  visit(b,detailFeatures(p,w,h,b,k,ctx))
 }
}

function recoverPeople(net,ctx,scans,weights,config){
 const {p,w,h,base}=ctx
 if(!base.length||w*h>config[24]*10000)return []
 scans.detail=detailView(net,p,w,h,config)
 const candidates=[],found=[]
 detailSamples(ctx,scans,config,(b,X)=>{
  const z=detailScore(X,weights)+config[23]/100
  if(z>=0)candidates.push({...b,score:.7+z})
 })
 for(const b of candidates.sort((a,b)=>b.score-a.score))
  if(!found.some(e=>iou(e,b)>config[22]/100))found.push(b)
 return found
}
const phases=[[1,0,0],[1/Math.sqrt(1.18),.5,-.5],[1.18**-.25,-.5,.25],[1.18**.25,.25,.5]]
// Convert regressions relative to the anchor and keep the strongest hypotheses per level.
function cells(z,U,s,ox=0,oy=0,stretch=1) {
 // Only decode boxes for the highest 60 scores. Insertion after ties preserves
 // raster order, which affects which box wins an equal-score clustering tie.
 const best=new Int32Array(60)
 let count=0
 for(let i=0;i<z.length;i+=5){
  const score=z[i]
  if(count===60&&score<=z[best[59]])continue
  let j=Math.min(count,59)
  while(j>0&&score>z[best[j-1]]){best[j]=best[j-1];j--}
  best[j]=i
  if(count<60)count++
 }
 const a=[]
 for(let n=0;n<count;n++){
  const i=best[n],k=i/5
  const h=s*12*Math.exp(Math.max(-1.5,Math.min(1.5,z[i+4]))/4)
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(1.35,z[i+3]))/2.25)*stretch
  const x=s*(k%(U-8)+1.5+ox+z[i+1])*stretch
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s,k,f:z.fm.slice(k*12,k*12+12)})
 }
 return a
}
class BodyDetector{
 constructor(bytes,mask){
  const {raw,length}=expandDetector(bytes)
  if(bytes.length>2570)throw Error('Model exceeds size limit')
  this.net=new GridNet(raw)
  const post=bytes.subarray(length)
  if(post.length===373){
   this.calibration=post.subarray(-6)
   if(!this.calibration[1])throw Error('Invalid size reference')
  }
  if(this.calibration||post.length===247||post.length===367){
   this.mix=post.subarray(this.calibration?-13:-7,this.calibration?-6:undefined)
   if(this.mix[0]<2||this.mix[0]>4||this.mix[1]<1||this.mix[1]>100)throw Error('Invalid grid parameters')
  }
  this.head=new PatchHead(this.mix?post.subarray(0,this.calibration?-13:-7):post)
  this.mask=mask
  this.strength=this.head.strength
 }
 raw(p,w,h,minH=64,step=1.18,flip=true,[factor,ox,oy]=[1,0,0],f=integral(p,w,h)){
  const raw=[]
  for(let s=minH*1.125/12*factor;s<h/9.6;s*=step){
    const g=layer(f,w,h,s,p,ox,oy)
    if(g.U<9||g.V<15)continue
    raw.push(...cells(this.net.run(g,flip),g.U,s,ox,oy))
  }
  return raw
 }
 detect(p,w,h,limit=.7,minH=64,fast=false,settings=null){
  if(!this.mix)return this.single(p,w,h,limit,minH)
  const count=fast&&this.calibration?1:this.mix[0]
  const f=integral(p,w,h)
  const views=phases.slice(0,count).map(phase=>this.single(p,w,h,-1.7,minH,phase,f))
  if(!settings||minH>h)return this.combine(views,h,limit)
  const normal=this.combine(views,h,-Infinity)
  return coverage(this,p,w,h,normal,minH,fast,f,settings,views).filter(b=>b.score>=limit)
 }
 combine(views,h,limit=.7){
  const [,overlap,weight,floor,cut,gain,scale]=this.mix
  const [boost=0,reference=45,fastCut,fastGain,fastScale,fastBoost]=this.calibration||[]
  const single=views.length===1
  const boxes=single?views[0]:fuse(views,overlap/100,weight/100,-floor/100)
  const ranked=peers(boxes,(single?fastGain:gain)/100,((single?fastScale:scale)-128)/100)
  // Partially offset the size penalty on distant pedestrians. Cap the
  // adjustment to avoid promoting arbitrarily small background details.
  const pivot=h*reference/100,shift=((single?fastCut:cut)-100)/100
  return ranked.map(b=>{
   const small=Math.max(0,Math.min(1,Math.log(pivot/b.h)))
   return {...b,score:b.score+(single?fastBoost:boost)/100*small-shift+.7}
  }).filter(b=>b.score>=limit).sort((a,b)=>b.score-a.score)
 }
 single(p,w,h,limit,minH,phase,f){
  const raw=this.raw(p,w,h,minH,1.18,true,phase,f)
  return voteRank(this,raw,p,w,h,limit)
 }
}

// Spatial prior and pixel classifier packed into 66 independently chosen byte seeds.
class HumanMask {
  constructor(bytes){
    if(bytes.length===500){
      // Minimum crop width as a percentage of height, then vertical calibration.
      this.crop=bytes[496]/100
      if(!(this.crop>0))throw Error('Invalid mask crop')
      this.curve=Uint8Array.from(bytes.subarray(497))
      bytes=bytes.subarray(0,496)
    }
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
  // During reranking only the uncertain strip is scored. Keep full-image
  // distances and colour histograms, but skip unused feature projections.
  features(p,contour=false,X=new Float32Array(2048*68)){
    const n=2048,P=this.P
    const diff=(i,j)=>Math.abs(p[4*i]-p[4*j])+Math.abs(p[4*i+1]-p[4*j+1])+Math.abs(p[4*i+2]-p[4*j+2])
    const L=new Float32Array(n),U=new Float32Array(n)
    for(let i=0;i<n;i++){
      const x=i%32,y=i>>5,z=i*68,r=p[i*4],g=p[i*4+1],b=p[i*4+2]
      const gray=(r+g+b)/765,sat=(Math.max(r,g,b)-Math.min(r,g,b))/128
      const l=L[i]=x?diff(i,i-1):0,u=U[i]=y?diff(i,i-32):0
      if(contour&&Math.abs(P[i])>=1)continue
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
        const j=from+k*step,z=j*68+16+(k<16?0:6),d=k?L[step>0?j:j+1]:0
        hi=Math.max(hi,d);total+=d
        if(contour&&Math.abs(P[j])>=1)continue
        let ds=1000
        for(let s=0;s<4;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300
        X[z+3]=Math.exp(-ds/50);X[z+4]=Math.exp(-hi/90)
        X[z+5]=P[j]*Math.exp(-ds/60)
      }
      hi=total=0
      for(let k=15;k>=0;k--){
        let j=from+k*step,z=j*68+28,d=k<15?L[step>0?j+1:j]:0
        hi=Math.max(hi,d);total+=d
        if(contour&&Math.abs(P[j])>=1)continue
        let ds=1000
        for(let s=12;s<20;s++)ds=Math.min(ds,diff(j,from+step*s))
        X[z]=hi/300;X[z+1]=total/600;X[z+2]=ds/300;X[z+3]=Math.exp(-ds/50)
      }
    }
    // For each edge cost, propagate both seed pairs in the same raster sweep.
    const A=new Float32Array(n),B=new Float32Array(n),C=new Float32Array(n),D=new Float32Array(n)
    for(let k=0;k<2;k++){
      for(let i=0;i<n;i++){
        const x=Math.abs(i%32-15.5)
        A[i]=x>13?0:1e5; B[i]=x<3?0:1e5
        C[i]=P[i]<-1.5?0:1e5; D[i]=P[i]>1.5?0:1e5
      }
      for(let t=0;t<4;t++){
        const d=t%2===0?1:-1
        for(let i=d>0?0:n-1;i>=0&&i<n;i+=d){
          if((d>0?i%32:31-i%32)>0){
            const j=i-d,v=L[d>0?i:j],w=k===0?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
            C[i]=Math.min(C[i],C[j]+w);D[i]=Math.min(D[i],D[j]+w)
          }
          const j=i-32*d
          if(j>=0&&j<n){
            const v=U[d>0?i:j],w=k===0?v+2:Math.min(128,(v*v)/90+1)
            A[i]=Math.min(A[i],A[j]+w);B[i]=Math.min(B[i],B[j]+w)
            C[i]=Math.min(C[i],C[j]+w);D[i]=Math.min(D[i],D[j]+w)
          }
        }
      }
      for(let i=0;i<n;i++){
        if(contour&&Math.abs(P[i])>=1)continue
        const z=i*68+32+k*4
        X[z]=Math.log1p(A[i]/80);X[z+1]=Math.log1p(B[i]/80)
        X[z+2]=(A[i]-B[i])/(A[i]+B[i]+30)
        X[z+3]=Math.exp(-A[i]/120)-Math.exp(-B[i]/120)
        X[z+8]=Math.log1p(C[i]/80);X[z+9]=Math.log1p(D[i]/80)
        X[z+10]=(C[i]-D[i])/(C[i]+D[i]+30)
        X[z+11]=Math.exp(-C[i]/120)-Math.exp(-D[i]/120)
      }
    }
    // Sample foreground and background colors from the learned prior.
    const key=new Int32Array(n),F=new Float32Array(16384),G=new Float32Array(16384)
    for(let k=0;k<5;k++){
      const shift=[6,5,4,5,4][k],local=k>2,size=1<<(8-shift)
      const bins=size**3
      const count=bins*(local?4:1)
      if(k){F.fill(0,0,count);G.fill(0,0,count)}
      for(let i=0;i<n;i++){
        const j=key[i]=((p[4*i]>>shift)*size+(p[4*i+1]>>shift))*size+(p[4*i+2]>>shift)+(local?(i>>9)*bins:0)
        if(P[i]>0)F[j]+=Math.min(1,P[i]/2);else G[j]+=Math.min(1,-P[i]/2)
      }
      for(let i=0;i<n;i++){
        if(contour&&Math.abs(P[i])>=1)continue
        const z=i*68+48+k*4,j=key[i],a=F[j],b=G[j]
        X[z]=Math.log1p(a);X[z+1]=Math.log1p(b)
        X[z+2]=(a-b)/(a+b+3);X[z+3]=(a-b)/(a+b+3)*P[i]
      }
    }
    return X
  }
  // Only reuse the feature map for synchronous internal scoring. The public
  // features() method still returns an independent array on each call.
  scoreFeatures(p,contour){
    this.work??=new Float32Array(2048*68)
    return this.features(p,contour,this.work)
  }
  // Accumulate four rows alongside each other in the original summation order.
  logit(X,i){
    let s=0
    const base=i*68,W=this.hidden
    for(let j=0;j<68;j++)s+=this.W[j]*X[base+j]
    if(W)for(let k=0;k<12;k+=4){
      let a=0,b=0,c=0,d=0
      for(let j=0,q=k*68;j<68;j++,q++){
        const v=X[base+j]
        a+=W[q]*v;b+=W[q+68]*v;c+=W[q+136]*v;d+=W[q+204]*v
      }
      s+=this.out[k]*Math.tanh(a);s+=this.out[k+1]*Math.tanh(b)
      s+=this.out[k+2]*Math.tanh(c);s+=this.out[k+3]*Math.tanh(d)
    }
    return s
  }
  predict(rgba,w,h,box){
    const width=Math.max(box.w,(this.crop||0)*box.h)
    const left=box.x+(box.w-width)/2
    const p=new Uint8Array(8192),n=2048
    for(let i=0;i<n;i++){
      const x=Math.max(0,Math.min(w-1,Math.floor(left+(i%32+.5)*width/32)))
      const y=Math.max(0,Math.min(h-1,Math.floor(box.y+((i>>5)+.5)*box.h/64)))
      const j=(y*w+x)*4
      p[i*4]=rgba[j];p[i*4+1]=rgba[j+1];p[i*4+2]=rgba[j+2]
    }
    const X=this.scoreFeatures(p,false),A=new Float32Array(n),result=new Uint8Array(n)
    for(let i=0;i<n;i++)A[i]=this.logit(X,i)
    // Two color-aware message passes favor neighboring pixels across weak edges.
    let r=A.slice(),b=new Float32Array(n)
    for(let t=0;t<2;t++){
      for(let i=0;i<n;i++){
        let v=0,m=0
        const x=i%32,y=i>>5
        const lo=Math.max(-2,-x),hi=Math.min(2,31-x)
        for(let dy=Math.max(-2,-y);dy<=Math.min(2,63-y);dy++)for(let dx=lo;dx<=hi;dx++){
          if(!dy&&!dx)continue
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
    if(!this.curve){
      for(let i=0;i<n;i++)result[i]=+(r[i]>-20)
      return result
    }
    // The learned silhouette expects some background on both sides.
    // Resample the continuous scores back to the detection box before
    // thresholding. The returned mask and the tracker keep the original box.
    const [bias,slope,curvature]=this.curve
    for(let y=0;y<64;y++){
      const t=(y+.5)/32-1,offset=bias-slope*t-curvature*t*t
      for(let x=0;x<32;x++){
        const u=Math.max(0,Math.min(31,15.5+(x-15.5)*box.w/width)),i=Math.floor(u),frac=u-i
        const k=y*32+i
        result[y*32+x]=+(r[k]*(1-frac)+r[y*32+Math.min(31,i+1)]*frac+offset>0)
      }
    }
    return result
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

// v12: the person detector (including grid settings), then 496 mask weights
// and four mask settings. All coordinates use the top-left pixel origin.
class TinyVision{
 constructor(bytes){
  if(!(bytes instanceof Uint8Array)||bytes.length!==3545)throw Error('Invalid TinyVision weights')
  this.mask=new HumanMask(bytes.subarray(-500))
  this.coverage=bytes.subarray(2260,-500)
  const c=this.coverage
  if(!c[0]||c[0]>=100||c[1]>100||!c[12]||c[12]>100||!c[14]||!c[15]||!c[16]||!c[17])throw Error('Invalid coverage settings')
  if(!c[23]||c[23]>100||c.subarray(24,28).includes(0)||!c[37]||c[37]>100||!c[41])throw Error('Invalid context settings')
  const learned=c.subarray(65)
  const view=new DataView(learned.buffer,learned.byteOffset,learned.byteLength)
  for(const [off,end] of [[48,68],[679,695]]){
   for(let i=off;i<end;i+=4){
    const v=view.getFloat32(i,true)
    if(!Number.isFinite(v)||((i===48||i>=679&&i<691)&&v<=0))throw Error('Invalid classifier scale')
   }
  }
  const config=learned.subarray(695)
  if(config[0]<50||config[1]<50||!config[3]||config[3]>100||config[24]>120||
     config.subarray(4,10).some((lo,i)=>lo+256*config[i+10]<80))
   throw Error('Invalid detail settings')
  this.person=new BodyDetector(bytes.subarray(0,2260),this.mask)
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,masks=true,threshold=.7,minHeight=64,time=null,fast=false,extended=!fast}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  const a=people?this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null):[]
  if(masks)for(const b of a)b.mask=this.mask.predict(p,w,h,b)
  return time===null?a:this.tracker.update(a,time)
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
