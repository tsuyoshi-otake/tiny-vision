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
function layer(f,w,h,s,p,ox=0,oy=0,uc,vc,gpu=false){
 const U=uc||Math.ceil(w/s)+6,V=vc||Math.ceil(h/s)+4,W=U*5,H=V*5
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
const tileCode='AGFzbQEAAAABDAFgCH9/f39/f39/AAMCAQAFAwEAAQcRAgZtZW1vcnkCAARsaW5lAAAKkwMBkAMCBH8NewNAIAT9AAQAIREgBP0ABBAhEiAE/QAEICETIAT9AAQwIRQgBP0ABAAhFSAE/QAEECEWIAT9AAQgIRcgBP0ABDAhGCADIQogACEIQQMhCwNAIAghCQNAIAr9AAQAIQ0gCv0ABBAhDiAK/QAEICEPIAr9AAQwIRAgCSAFQQBsav0JAgAhDCARIAwgDf3mAf3kASERIBIgDCAO/eYB/eQBIRIgEyAMIA/95gH95AEhEyAUIAwgEP3mAf3kASEUIAkgBUEBbGr9CQIAIQwgFSAMIA395gH95AEhFSAWIAwgDv3mAf3kASEWIBcgDCAP/eYB/eQBIRcgGCAMIBD95gH95AEhGCAKQcAAaiEKIAlBBGohCSAJIAggBSAHbGpJDQALIAggBmohCCALQQFrIgsNAAsgASAR/QsEACABIBL9CwQQIAEgE/0LBCAgASAU/QsEMCABIBX9CwRAIAEgFv0LBFAgASAX/QsEYCABIBj9CwRwIAAgBUECbGohACABQYABaiEBIAEgAkkNAAsL'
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
// Taylor coefficients of sigmoid at spacing 1/32. For |r| <= 1/64,
// |sigmoid^(5)(x+r)| / sigmoid(x) <= 1.02. See the parity notes.
// Only use the short path if both ends round to the same Float32.
const sigmoidTable=new Float64Array(257*5)
for(let j=0,i=0;j<=256;j++,i+=5){
 const s=1/(1+Math.exp(4-j/32)),d=s*(1-s),v=1-2*s
 sigmoidTable[i]=s
 sigmoidTable[i+1]=d
 sigmoidTable[i+2]=d*v/2
 sigmoidTable[i+3]=d*(1-6*d)/6
 sigmoidTable[i+4]=d*v*(1-12*d)/24
}
function estimateSiLU(x,k){
 const j=k*5,t=sigmoidTable,r=x-(k-128)/32
 return x*(t[j]+r*(t[j+1]+r*(t[j+2]+r*(t[j+3]+r*t[j+4]))))
}
function activate(a,start,end){
 // Overlap independent polynomials. If any rounding is uncertain, process
 // these four inputs individually with the original per-value guard.
 let i=start
 while(i<end){
  if(i+3<end){
   const x=a[i],y=a[i+1],z=a[i+2],w=a[i+3]
   if(Math.abs(x)<=4&&Math.abs(y)<=4&&Math.abs(z)<=4&&Math.abs(w)<=4){
    const X=estimateSiLU(x,(x*32+128.5)|0),Y=estimateSiLU(y,(y*32+128.5)|0)
    const Z=estimateSiLU(z,(z*32+128.5)|0),W=estimateSiLU(w,(w*32+128.5)|0)
    const loX=Math.fround(X*(1-1e-11)),loY=Math.fround(Y*(1-1e-11))
    const loZ=Math.fround(Z*(1-1e-11)),loW=Math.fround(W*(1-1e-11))
    if(loX===Math.fround(X*(1+1e-11))&&loY===Math.fround(Y*(1+1e-11))&&
       loZ===Math.fround(Z*(1+1e-11))&&loW===Math.fround(W*(1+1e-11))){
     a[i]=loX;a[i+1]=loY;a[i+2]=loZ;a[i+3]=loW
     i+=4;continue
    }
   }
  }
  const stop=Math.min(i+4,end)
  for(;i<stop;i++){
   const x=a[i]
   if(Math.abs(x)<=4){
    const y=estimateSiLU(x,(x*32+128.5)|0)
    const lo=Math.fround(y*(1-1e-11)),hi=Math.fround(y*(1+1e-11))
    if(lo===hi){a[i]=lo;continue}
   }
   a[i]=x/(1+Math.exp(-x))
  }
 }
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
  return this.forward(grid.m,grid.U,grid.V,0)
 }
 // The two pyramid models have identical first and second convolutions.
 // SIMD and scalar accumulation can round differently, so never mix them.
 // Optional third head shares layer three with the first head as well.
 pair(grid,other,fine){
  if(fine&&(fine===this||fine===other||other===this||
      !!fine.wasm!==!!this.wasm||!!this.wasm!==!!other.wasm))
   return [this.run(grid),other.run(grid),fine.run(grid)]
  if(other===this||!!this.wasm!==!!other.wasm)return [this.run(grid),other.run(grid)]
  return this.forward(grid.m,grid.U,grid.V,0,other,fine)
 }
 forward(m,W,H,first,other,fine){
  this.allocate(W*H*16+128)
  const a=this.a
  let src=10000,dst=src+this.capacity,second,third
  if(first)a.set(m,src)
  else for(let k=0;k<m.length;k+=15)for(let j=0;j<15;j++)a[src+k+j]=(m[k+j]-shifts[j])/divisors[j]
  for(let layer=first;layer<this.conv.length;layer++){
   const {d,c,kw,wp,bp,weights,bias}=this.conv[layer]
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
   activate(a,dst,dst+u*v*16)
   let b=src;src=dst;dst=b;W=u;H=v
   // Copy only the live Float32 activations into the other workspace
   // before this grid overwrites them. Each branch keeps its own head.
   if(layer===1&&other)second=other.forward(a.subarray(src,src+W*H*16),W,H,2)
   if(layer===2&&fine)third=fine.forward(a.subarray(src,src+W*H*16),W,H,3)
  }
  const out=this.project(a,src,W,H)
  if(fine)return [out,second,third]
  return other?[out,second]:out
 }
 // Both engines use the same box regression and patch features.
 project(a,src,W,H){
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
function unpackCodes(bytes,dst,first=0) {
 const f=Array.from(bytes.subarray(0,7))
 f.push(256-f.reduce((a,b)=>a+b,0))
 const table=new Uint8Array(256),start=[]
 for(let i=0,n=0;i<8;i++){
  if(f[i]<=0)throw Error('Invalid rANS table')
  start.push(n);table.fill(i,n,n+f[i]);n+=f[i]
 }
 let state=new DataView(bytes.buffer,bytes.byteOffset).getUint32(7,true),p=11
 for(let k=first*8;k<14760;k+=3){
  let b=state&255,v=table[b],j=k>>3,s=k&7
  state=(state>>>8)*f[v]+b-start[v]
  // Deltas are differences of three-bit codes modulo eight. Preserve
  // adjacent codes even when a coefficient straddles two bytes.
  if(first){
   const prior=((dst[j]|(dst[j+1]<<8))>>>s)&7
   v=prior^((prior+v)&7)
  }
  dst[j]^=v<<s
  if(s>5)dst[j+1]^=v>>(8-s)
  while(state<8388608){
   if(p>=bytes.length)throw Error('Truncated detector')
   state=state*256+bytes[p++]
  }
 }
 if(state!==8388608)throw Error('Bad rANS end state')
 return p
}
function expandDetector(bytes){
 const raw=new Uint8Array(2035)
 const p=unpackCodes(bytes,raw)
 if(p+190>bytes.length)throw Error('Truncated weights')
 raw.set(bytes.subarray(p,p+190),1845)
 return {raw,length:p+190}
}
// Adaptive rANS. The CRC covers all 5334 expanded bytes.
function checksum25(a){
 let crc=-1
 for(let p=0;p<a.length;p++){
  crc^=a[p]
  for(let j=0;j<8;j++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
 }
 return ~crc>>>0
}

// Reconstruct the grid frequency allocation and payload from
// the decoded kernel symbols. This avoids storing three redundant tables.
function restore25(codes,dst){
 const hist=new Uint32Array(8),freq=new Uint16Array(8).fill(1),start=new Uint16Array(8)
 for(const c of codes)hist[c]++
 for(let i=0;i<248;i++){
  let top=-1,idx=0
  for(let j=0;j<8;j++){
   const score=hist[j]*Math.log1p(1/freq[j])
   if(score>top){top=score;idx=j}
  }
  freq[idx]++
 }
 for(let j=1;j<8;j++)start[j]=start[j-1]+freq[j-1]
 const lower=1<<23
 let p=dst.length,state=lower
 for(let i=codes.length-1;i>=0;i--){
  const x=codes[i],n=freq[x]
  while(state>=lower*n){
   if(p<=11)throw Error('Invalid compact kernel size')
   dst[--p]=state&255
   state>>>=8
  }
  state=Math.floor(state/n)*256+start[x]+state%n
 }
 if(p!==11)throw Error('Invalid compact kernel size')
 dst.set(freq.subarray(0,7))
 new DataView(dst.buffer,dst.byteOffset,11).setUint32(7,state,true)
}

// Both directions use this field order. The encoder supplies readGrid,
// while the decoder supplies each value through the bits/symbol callbacks.
// end() reports the file bytes consumed for one of the 49 published rows.
function fields25(model,bits,symbol,end,readGrid){
 const reference=new Uint8Array(4920),affine=new Uint16Array(80),head=new Uint8Array(30)
 function signed(x,n){return x<<(32-n)>>(32-n)}
 function residual(ctx,delta,n){
  const q=signed(delta,n),u=(q<<1)^(q>>31)
  const k=symbol(ctx,n+1,32-Math.clz32(u))
  const r=k?(1<<(k-1))+bits(u,k-1):0
  return (r>>>1)^-(r&1)
 }
 function grid(branch,start,stop,shared){
  const counts=[1080,1152,1152,1152,384].slice(shared)
  const n=counts.reduce((a,b)=>a+b),off=reference.length-n
  const section=model.subarray(start,stop)
  const codes=readGrid?readGrid(section,n):new Uint8Array(n)
  if(!branch)end() // One header serves all three grids.
  let i=0
  for(const count of counts){
   for(let k=0;k<count;k++,i++){
    const step=i+off<4536?3:1
    const x=i%step,y=Math.floor(i/step)%3
    let sum=(x?signed(codes[i-1],3):0)+(y?signed(codes[i-step],3):0)
    if(!branch){
     // Adjacent orientation bins in the first HOG layer are related.
     const channel=Math.floor(i/9)%15
     if(i<1080&&channel&&channel<8)sum+=2*signed(codes[i-9],3)
     const sign=sum<0?-1:1
     codes[i]=(symbol(Math.min(3,Math.abs(sum)),8,(codes[i]*sign)&7)*sign)&7
    }else{
     // Store the absolute distance between signed weights. Near a range
     // boundary only one sign may be possible, so omit the redundant bit.
     const ref=signed(reference[i+off],3),room=Math.min(3-ref,ref+4)
     const delta=signed(ref+codes[i],3)-ref
     const d=symbol(10*branch+(room===0?1:0),8,Math.abs(delta))
     let sign=ref<0?1:-1
     if(d&&d<=room){
      sign=sum<0?-1:1
      if(symbol(10*branch+2+(sum?1:0),2,+(delta*sign<0)))sign=-sign
     }
     if(ref+d*sign< -4||ref+d*sign>3)throw Error('Invalid grid distance')
     codes[i]=(d*sign)&7
    }
    reference[i+off]=(reference[i+off]+codes[i])&7
   }
   end()
  }
  if(!readGrid)restore25(codes,section)
  // Preserve half-float bit patterns. A and B predict the exact bit
  // difference from their reference, including sign changes and carries.
  const m=32*(5-shared)
  for(let i=0;i<m;i+=2){
   const p=stop+i,j=80-m/2+i/2
   const old=model[p]|(model[p+1]<<8)
   const a=branch?(affine[j]+residual(30+j%2,old-affine[j],16))&65535:
    bits(old,10)+1024*symbol(32+j%2,64,old>>>10)
   affine[j]=a
   model[p]=a;model[p+1]=a>>>8
  }
  end()
  for(let i=0;i<30;i++){
   const p=stop+m+i,v=model[p],b=head[i]
   if(!branch)head[i]=model[p]=bits(v,8)
   else if(i<20){
    const lo=b+symbol(40,16,(v-b)&15)
    const hi=(b>>4)+symbol(40,16,((v>>4)-(b>>4))&15)
    head[i]=model[p]=(lo&15)|(hi<<4)
   }else head[i]=model[p]=b+residual(41,v-b,8)
  }
  end()
 }
 function literal(a,b){
  for(let p=a;p<b;p++)model[p]=bits(model[p],8)
  end()
 }
 function config(a,b){
  // Percentages often come in steps of five. Code quotient and remainder.
  for(let p=a;p<b;p++){
   const v=model[p]
   const value=5*symbol(60,52,Math.floor(v/5))+symbol(61,5,v%5)
   if(value>255)throw Error('Invalid compact setting')
   model[p]=value
  }
  end()
 }
 // Signed-byte predictors use only previously decoded coefficients.
 // Use a shared alphabet for the upper zigzag nibble and four raw bits.
 function rank(start,count,context=()=>0,predict=()=>0){
  // The signed view wraps both the forward and inverse deltas modulo 256.
  const w=new Int8Array(model.buffer,model.byteOffset+start,count)
  for(let i=0;i<count;i++){
   const ref=Math.round(predict(w,i)),q=signed(w[i]-ref,8),z=(q<<1)^(q>>31)
   const v=16*symbol(70+context(i),16,z>>4)+bits(z,4)
   w[i]=ref+((v>>>1)^-(v&1))
  }
  return w
 }
 function hog(w,i,j){
  return ((j%8?w[i-1]:0)+(j%32>=8?w[i-8]:0)+(j>=32?w[i-32]:0))/4
 }

 // Base grid, four patch classifiers and the contour classifier.
 grid(0,0,1697,0)
 for(let k=0;k<5;k++){
  const start=1887+60*k,n=k<4?54:112
  for(let p=start;p<start+n;p++){
   const v=model[p]
   model[p]=symbol(50,16,v&15)|(symbol(50,16,v>>4)<<4)
  }
  for(let p=start+n;p<start+n+6;p++)model[p]=bits(model[p],8)
  if(k>=3)end()
 }
 literal(2245,2246);literal(2246,2247)
 config(2247,2260);config(2260,2283);config(2283,2325)
 // Preserve the raw scales and biases at the end of each classifier.
 const score=rank(2325,48)
 literal(2373,2393)
 rank(2393,611,()=>0,(w,i)=>i<48?score[i]/2:i<51?0:
  i<499?hog(w,i,i-51):i>=507?w[i-8]/2:0)
 literal(3004,3020);config(3020,3045)

 // Shared layers, auxiliary grids A/B, rankers and head classifier.
 grid(1,3045,3263,3)
 grid(2,3357,4075,2)
 const group=i=>i<45?0:1
 const first=rank(4201,153,group)
 literal(4354,4366)
 rank(4366,153,group,(_,i)=>first[i]/2)
 literal(4519,4531)
 rank(4531,360,()=>2,(w,i)=>i<320?hog(w,i,i):0)
 literal(4891,4903)
 config(4903,4921);config(4921,4928);literal(4928,4929);config(4929,4933)
 rank(4933,46,()=>0,(_,i)=>i<45?first[i]/2:0)
 literal(4979,4987);config(4987,4989);config(4989,4991)

 // Base verification, crowd evidence, and overlapping people.
 rank(4991,135);end()
 literal(5126,5134)
 config(5134,5141);config(5141,5142)
 rank(5142,84);end()
 literal(5226,5234)
 config(5234,5244);config(5244,5246);config(5246,5249)
 rank(5249,74);end()
 literal(5323,5331)
 config(5331,5334)
}

// The first four bytes are the rANS state, followed by CRC-32. All
// adaptive alphabets start with a half-count per symbol. The decoder
// reconstructs frequencies solely from preceding decoded symbols.
function expand25(bytes,report){
 if(!(bytes instanceof Uint8Array)||bytes.length<8)throw Error('Invalid compact weights')
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
 const model=new Uint8Array(5334),tables=new Map(),lower=1<<23
 let pos=8,state=view.getUint32(0,true),row=0,start=0
 if(state<lower||state>=lower*256)throw Error('Invalid compact state')
 function end(){
  if(report)report(row,start,pos-start)
  row++;start=pos
 }
 function advance(lo,hi){
  state=(state>>>16)*(hi-lo)+(state&65535)-lo
  while(state<lower){
   if(pos>=bytes.length)throw Error('Truncated compact weights')
   state=state*256+bytes[pos++]
  }
 }
 function bits(_,n){
  if(!n)return 0
  const scale=1<<(16-n),v=(state&65535)>>>(16-n)
  advance(v*scale,(v+1)*scale)
  return v
 }
 function symbol(id,n){
  let t=tables.get(id)
  if(!t){t=new Uint32Array(n+1).fill(1);t[n]=n;tables.set(id,t)}
  const total=t[n],slot=Math.ceil(((state&65535)+1)*total/65536)-1
  let v=0,c=0
  while(c+t[v]<=slot)c+=t[v++]
  advance(Math.floor(c*65536/total),Math.floor((c+t[v])*65536/total))
  t[v]+=2;t[n]+=2
  return v
 }
 fields25(model,bits,symbol,end)
 if(pos!==bytes.length||state!==lower)throw Error('Invalid compact weight stream')
 if(view.getUint32(4,true)!==checksum25(model))throw Error('Invalid compact checksum')
 return model
}
// Group grid predictions. Every element has x,y,w,h (top-left boxes), score, s and 12-D f.
function cluster(raw,W,H,cap=15,local=0){
 let z=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const out=[]
 while(z.length&&out.length<cap){
  const b=z[0]
  let x=0,y=0,w=0,h=0,t=0
  for(let e of z){
   const u=iou(e,b)
   if(u>.45){
    const k=Math.exp(4*(e.score-b.score))*u**3
    t+=k;x+=k*(e.x+e.w*.5);y+=k*(e.y+e.h*.5);w+=k*e.w;h+=k*e.h
   }
  }
  // The optional suppression pass keeps the strongest cell's geometry.
  if(local){x=b.x+b.w*.5;y=b.y+b.h*.5;w=b.w;h=b.h}
  else{x/=t;y/=t;w/=t;h/=t}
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
   if(u<(local||.35)&&e!==b)rem.push(e)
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
// Use in the scope of cluster(), iou() and appearance().
// No weight changes. A slow and a fast option share the same geometry.
function voteRank(net,raw,p,W,H,limit=.7,fast=false) {
 const head=net.head,sorted=raw.slice().sort((a,b)=>b.score-a.score).slice(0,350)
 const scored=[]
 for(let d of cluster(sorted,W,H)){
   let q=0
   for(const shift of fast?[0]:[0,.03,-.03]){
     const b={...d,y:d.y+d.h*shift,cy:d.cy+d.h*shift,xf:d.xf.slice()}
     q+=head.score(p,W,H,b,head.predict(appearance(b,p,W,H)))
   }
   q/=fast?1:3
   const extra=.5*(Math.max(0,.4-d.cy/H)+Math.max(0,.3-d.h/H))
   const score=q+.7-head.threshold+extra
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
function wideView(net,...args){return runViews(net,wideViewSteps(net,...args))}
function* wideViewSteps(net,p,w,h,minH,fast,settings){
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
 const raw=yield {p:a,w:W,h:H,minH:start}
 const candidates=net.combine([voteRank(net,raw,a,W,H,-1.7,fast)],H,-Infinity)
 return candidates.map(e=>clipPerson(e,w,h,W/w)).filter(b=>b.h>0&&b.w>0)
}

function clipPerson(e,w,h,scale=1,pad=0){
 const x=Math.max(0,(e.x-pad)/scale),y=Math.max(0,e.y)
 return {...e,x,y,w:Math.min(w,(e.x+e.w+pad)/scale)-x,h:Math.min(h,e.y+e.h)-y}
}

// When a scene already has people, use a denser grid near the horizon.
// Cap the work on large inputs and reuse the luminance integral.
function farView(net,...args){return runViews(net,farViewSteps(net,...args))}
function* farViewSteps(net,p,w,h,base,f,settings){
 if(!base.length)return []
 const [crop,areaLimit,areaRef,s1,s2,s3,maxScale,maxH,overlap,cut,center]=settings
 const area=w*h,scales=area<=areaLimit*10000?[s1/10,s2/10]:[s3/10*Math.max(1,Math.sqrt(area/(areaRef*10000)))]
 const raw=yield {p,w,h,f,scales:scales.filter(s=>s<maxScale/10),rows:h*(crop/100)}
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

function coverage(net,...args){return runViews(net,coverageSteps(net,...args))}
function* coverageSteps(net,p,w,h,normal,minH,fast,f,settings,views=[],onEmpty,onDetail){
 const wide=yield* wideViewSteps(net,p,w,h,minH,fast,settings)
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
 if(minH<=64)extra.push(...yield* farViewSteps(net,p,w,h,base,f,settings.subarray(12)))
 let kept=base.slice()
 for(const b of extra.sort((a,b)=>b.score-a.score))
  if(!kept.some(e=>iou(b,e)>overlap/100)&&!normal.some(e=>e.score>b.score&&iou(b,e)>overlap/100))kept.push(b)
 if(!fast&&minH<=64&&settings.length>23)kept=yield* contextPeopleSteps(net,p,w,h,normal,wide,views,kept,settings.subarray(23),onEmpty,onDetail)
 // Retain original weak hypotheses at lower thresholds unless replaced.
 const additions=kept.slice(base.length)
 for(const b of normal)if(b.score<.7&&!additions.some(e=>e.score>=b.score&&iou(b,e)>overlap/100))kept.push(b)
 return kept.sort((a,b)=>b.score-a.score)
}
// A second view near the horizon uses the original weights on a 2x image.
// Each source pixel is sampled exactly once at an even grid coordinate.
function zoomView(net,...args){return runViews(net,zoomViewSteps(net,...args))}
function* zoomViewSteps(net,p,w,h,cfg){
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
 const raw=yield {p:a,w:W,h:H,phase:[1,.5,-.5],scales:[s0/10,s1/10,s2/10,s3/10]}
 return voteRank(net,raw,a,W,H,-2,true).map(d=>({...d,x:d.x/2,y:d.y/2,w:d.w/2,h:d.h/2}))
}

function localSupport(box,others,overlap,floor){
 let best=floor
 for(const b of others)if(iou(box,b)>overlap/100)best=Math.max(best,b.score)
 return best
}

function zoomPeople(net,...args){return runViews(net,zoomPeopleSteps(net,...args))}
function* zoomPeopleSteps(net,p,w,h,normal,base,cfg,scans){
 const [minimum,area,height,dup,separate,overlap,peerGain,supportGain,cost]=cfg.subarray(5)
 if(base.length<minimum||w*h>area*10000)return []
 const candidates=yield* zoomViewSteps(net,p,w,h,cfg)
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
// the tracker, and duplicate reflections are suppressed below.
function borderView(net,...args){return runViews(net,borderViewSteps(net,...args))}
function* borderViewSteps(net,p,w,h,cfg){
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
 const raw=yield {p:a,w:W,h:H,minH:anchor}
 return net.combine([voteRank(net,raw,a,W,H,-2.8,true)],H,-Infinity).map(b=>({
  x:(b.x-x0)/factor,y:(b.y-y0)/factor,w:b.w/factor,h:b.h/factor,score:b.score,label:'person'
 }))
}

function borderPeople(net,...args){return runViews(net,borderPeopleSteps(net,...args))}
function* borderPeopleSteps(net,p,w,h,normal,wide,base,cfg,scans){
 const [minH,minW,visibleH,visibleW,dup,margin,support,gain,cut,isolated]=cfg.subarray(5)
 const add=[]
 const boxes=yield* borderViewSteps(net,p,w,h,cfg)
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

function contextPeople(net,...args){return runViews(net,contextPeopleSteps(net,...args))}
function* contextPeopleSteps(net,p,w,h,normal,wide,views,kept,cfg,onEmpty,onDetail){
 const base=kept.filter(b=>b.score>=.7)
 const scans={zoom:[],border:[]}
 const extra=yield* zoomPeopleSteps(net,p,w,h,normal,base,cfg,scans)
 const border=extra.length
 extra.push(...yield* borderPeopleSteps(net,p,w,h,normal,wide,base,cfg.subarray(14),scans))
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
  accepted.push(...yield* recoverPeopleSteps(net,ctx,scans,learned.subarray(68,695),learned.subarray(695),onEmpty,onDetail))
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
function detailView(net,...args){return runViews(net,detailViewSteps(net,...args))}
function* detailViewSteps(net,p,w,h,config){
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
 const scales=Array.from({length:6},(_,i)=>(config[4+i]+256*config[10+i])/20)
 const raw=yield {p:a,w:W,h:H,scales}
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

function detailSamples(ctx,scans,config,visit,normalOnly=false){
 const {p,w,h,normal,wide,base}=ctx
 const sources=normalOnly?[[],normal]:[scans.detail,normal,wide,scans.border,scans.zoom]
 for(let k=0;k<sources.length;k++)for(const box of sources[k]){
  const b=clipPerson(box,w,h)
  if(b.w<config[17]||b.h<config[18]||b.h<box.h*(config[19]/100)||b.w<box.w*(config[20]/100))continue
  if((k>0&&box.score< -config[21]/100)||base.some(e=>iou(b,e)>config[22]/100))continue
  visit(b,detailFeatures(p,w,h,b,k,ctx))
 }
}

function recoverPeople(net,...args){return runViews(net,recoverPeopleSteps(net,...args))}
function* recoverPeopleSteps(net,ctx,scans,weights,config,onEmpty,onDetail){
 const {p,w,h,base}=ctx
 if(w*h>config[24]*10000)return []
 if(!base.length){
  // Reuse the normal boxes, geometry and classifier without another grid pass.
  if(onEmpty)detailSamples(ctx,scans,config,(b,X)=>onEmpty(b,detailScore(X,weights)+config[23]/100),true)
  return []
 }
 scans.detail=yield* detailViewSteps(net,p,w,h,config)
 const candidates=[],found=[]
 detailSamples(ctx,scans,config,(b,X)=>{
  const z=detailScore(X,weights)+config[23]/100
  if(onDetail)onDetail(b,z)
  if(z>=0)candidates.push({...b,score:.7+z})
 })
 for(const b of candidates.sort((a,b)=>b.score-a.score))
  if(!found.some(e=>iou(e,b)>config[22]/100))found.push(b)
 return found
}
const phases=[[1,0,0],[1/Math.sqrt(1.18),.5,-.5],[1.18**-.25,-.5,.25],[1.18**.25,.25,.5]]
// Convert regressions relative to the anchor and keep the strongest hypotheses per level.
function cells(z,U,s,ox=0,oy=0,stretch=1,maxWidth=1.35) {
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
  const w=h*.37*Math.exp(Math.max(-1.35,Math.min(maxWidth,z[i+3]))/2.25)*stretch
  const x=s*(k%(U-8)+1.5+ox+z[i+1])*stretch
  const y=s*(Math.floor(k/(U-8))+5.5+oy+1.5*z[i+2])
  a.push({x:x-w/2,y:y-h/2,w,h,score:z[i],s,k,f:z.fm.slice(k*12,k*12+12)})
 }
 return a
}
// Each view produces a sequence of grids with a common image and origin.
// Yield only the expensive scans. Geometry and decisions about the next
// view are shared between the synchronous and asynchronous engines.
function* viewLevels({p,w,h,minH,step=1.18,phase=[1,0,0],f=integral(p,w,h),scales,rows},gpu){
 const [factor,ox,oy]=phase
 function at(s){
  const g=layer(f,w,h,s,p,ox,oy,0,rows?Math.ceil(rows/s)+4:0,gpu)
  return {g,s,ox,oy}
 }
 if(scales){
  for(const s of scales)yield at(s)
 }else{
  for(let s=minH*1.125/12*factor;s<h/9.6;s*=step)yield at(s)
 }
}
function cpuView(net,view){
 const raw=[]
 for(const {g,s,ox,oy} of viewLevels(view,false))
  if(g.U>=9&&g.V>=15)raw.push(...cells(net.net.run(g),g.U,s,ox,oy))
 return raw
}
function runViews(net,steps){
 let item=steps.next()
 while(!item.done)item=steps.next(cpuView(net,item.value))
 return item.value
}
class BodyDetector{
 constructor(bytes){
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
 }
 raw(p,w,h,minH=64,step=1.18,flip=true,[factor,ox,oy]=[1,0,0],f=integral(p,w,h)){
  return cpuView(this,{p,w,h,minH,step,phase:[factor,ox,oy],f})
 }
 detect(...args){
  return runViews(this,this.views(...args))
 }
 *views(p,w,h,limit=.7,minH=64,fast=false,settings=null,onEmpty,onDetail){
  const count=fast&&this.calibration?1:this.mix?.[0]||1
  const f=integral(p,w,h),views=[]
  for(const phase of phases.slice(0,count)){
   const raw=yield {p,w,h,minH,phase,f}
   views.push(voteRank(this,raw,p,w,h,this.mix?-1.7:limit))
  }
  if(!this.mix)return views[0]
  if(!settings||minH>h)return this.combine(views,h,limit)
  const normal=this.combine(views,h,-Infinity)
  const all=yield* coverageSteps(this,p,w,h,normal,minH,fast,f,settings,views,onEmpty,onDetail)
  return all.filter(b=>b.score>=limit)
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
// Collect a supplemental proposal for each distinct peak in a full-height scan.
function scalePeaks(detector,p,w,h,raw,minW=5,minH=24,cap=15,local=0){
 const out=[]
 for(const d of cluster(raw,w,h,cap,local)){
  const q=detector.head.predict(appearance(d,p,w,h)),z=detector.head.score(p,w,h,d,q)
  const b=clipPerson({x:d.x,y:d.y,w:d.w,h:d.h,score:z+.7-detector.head.threshold,label:'person'},w,h)
  if(b.w>=minW&&b.h>=minH)out.push({b,q,x:d.xf})
 }
 return out
}
function peakVector(p,w,h,b,peak,pyramid,base,compact=false){
 const context=extraFeatures(b,3,[],[],[[],[]],base,p,w,h)
 const row=context.slice(2,24).concat(context.slice(32))
 const x=b.x+b.w/2,y=b.y+b.h/2
 let other=-8,top=-8,near=0,close=0,align=0,above=0
 for(const e of pyramid)if(e!==peak){
  const a=e.b,dy=(y-a.y-a.h/2)/b.h,dx=(x-a.x-a.w/2)/b.h,dh=Math.log(a.h/b.h)
  const prob=1/(1+Math.exp(-a.score))
  top=Math.max(top,a.score)
  if(Math.abs(dx)<.25)above=Math.max(above,prob)
  if(iou(b,a)>.2){other=Math.max(other,a.score);continue}
  const sim=prob*Math.exp(-2*dx*dx-4*dh*dh)
  near+=sim;close=Math.max(close,sim)
  align+=sim*Math.exp(-30*dy*dy)
 }
 row.push(other,top,above,Math.log1p(near),close,Math.log1p(align),peak.q)
 return compact?row.concat(peak.x):row.concat(peak.x,...patchDescriptor(p,w,h,b))
}
// Apply after mergeScale, only to members of the original >=.7 base set.
// pyramids contains both unfiltered arrays returned by scalePeaks.
function voteSize(b,pyramids,w,h,overlap,code){
 let dw=0,dh=0
 for(const peaks of pyramids){
  let best,u=0
  for(const {b:p} of peaks){
   const v=iou(b,p)
   if(v>u){best=p;u=v}
  }
  if(u>=overlap){
   dw+=Math.log(best.w/b.w)
   dh+=Math.log(best.h/b.h)
  }
 }
 // code/128 is the total vote. A missing branch contributes zero change.
 const width=b.w*Math.exp(code*dw/256),height=b.h*Math.exp(code*dh/256)
 return clipPerson({...b,x:b.x+(b.w-width)/2,y:b.y+(b.h-height)/2,w:width,h:height},w,h)
}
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
function keepBase(model,p,w,h,b,base,pyramids,support=false){
 const [large,standard,edge,score,small,margin,protectedCutoff]=model.guard
 if((support&&b.h<small)||b.score>=score/100||b.h>=large/100*h||
    Math.min(b.x,w-b.x-b.w)<edge/100*b.w||Math.min(b.y,h-b.y-b.h)<edge/100*b.h)return true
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
// rawDetail contains every detailSamples result, including accepted ones,
// with b.score replaced by detailScore(X,weights)+config[23]/100.
function peerVector22(model,p,w,h,q,base,evidence,rawDetail,bytes){
 const x=baseEvidence(model,p,w,h,q,base,evidence)
 const [size,,,,,,pivot,span,low,high]=bytes.subarray(92)
 const limit=model.config[2]/100
 function support(boxes){
  let best=0,score=0,max=-high,mass=0,count=0
  for(const b of boxes){
   const u=iou(q,b)
   if(u>best){best=u;score=u*b.score}
   if(u>=limit){max=Math.max(max,b.score);count++}
   mass+=u*u/(1+Math.exp(-b.score))
  }
  return [best,score,max,mass,count]
 }
 const d=support(rawDetail)
 const small=Math.max(0,Math.min(1,(pivot-q.h)/span))
 const v=[q.score,Math.log(q.h/size),x[0],...x.slice(20,25),small,small*q.score,
  Math.log1p(d[4]),d[2],d[3],...x.slice(0,3),...x.slice(6,19),...x.slice(19,27),...x.slice(43,55)]
 const t=evidence.map(peaks=>support(peaks.map(e=>e.b)))
 const mean=z=>z.reduce((a,b)=>a+b,0)/z.length
 const std=z=>{const m=mean(z);return Math.sqrt(mean(z.map(s=>(s-m)**2)))}
 const col=i=>t.map(a=>a[i])
 const u=col(0),score=col(1).map(z=>Math.max(-low,Math.min(high,z)))
 for(let j=0;j<4;j++)v.push(Math.max(...col(j)))
 for(let j=0;j<4;j++)v.push(mean(col(j)))
 v.push(std(score),std(u),Math.max(...score)-Math.min(...score))
 const best=55+8*u.indexOf(Math.max(...u))
 v.push(...x.slice(best,best+8))
 for(let j=55;j<63;j++)v.push((x[j]+x[j+8]+x[j+16]+x[j+24])/4)
 for(let j=55;j<63;j++)v.push(Math.abs(x[j]-x[j+8]))
 return v
}

function peerScore22(bytes,v,box,count,scene=null){
 const [size,margin,minimum,small,large,blend]=bytes.subarray(92)
 if(scene&&(box.h>=size||count<scene[0]))return -Infinity
 if(box.h>=size&&count<minimum)return -Infinity
 const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
 let s=0
 for(let j=0;j<84;j++)s+=v[j]*d.getInt8(j)
 const threshold=scene?scene[1]:box.h<size?small:large
 const z=s*d.getFloat32(84,true)+d.getFloat32(88,true)-Math.log(threshold/(100-threshold))
 if(box.h>=size)return z
 const raw=box.score+margin/100
 // Standard requires support from both the candidate and the other grids.
 return raw+blend/100*(scene?z-raw:Math.max(0,z-raw))
}

// Call with the four pyramids and merged boxes BEFORE keepBase.
// Return additions only. The scores of all prior detections stay fixed.
function peers22(model,p,w,h,base,evidence,rawDetail,merged,bytes,scene=null){
 if(bytes.length!==102)throw Error('Invalid peer model')
 const c=model.config,limit=c[2]/100,kept=merged.filter(b=>b.score>=.7)
 const candidates=[],found=[]
 for(const b of rawDetail){
  const q=clipPerson(b,w,h)
  if(scene&&q.h>=bytes[92])continue
  if(q.w<c[12]||q.h<c[13]||q.h>=bytes[92]&&base.length<bytes[94])continue
  if(base.some(a=>iou(q,a)>=limit)||kept.some(a=>iou(q,a)>=limit))continue
  const v=peerVector22(model,p,w,h,q,base,evidence,rawDetail,bytes)
  const z=peerScore22(bytes,v,q,base.length,scene)
  if(z>=0)candidates.push({...q,score:.7+z})
 }
 for(const q of candidates.sort((a,b)=>b.score-a.score))
  if(!found.some(a=>iou(q,a)>=limit))found.push(q)
 return found
}
// Additional weak pair evidence from independent streams already available in photo mode.
function stream24(p,b,stream,skip){
 let best=0,u=0,vote=0,feet=0,head=0,mass=0,diff=0,high=-8
 for(const peak of stream){
  const q=peak.b||peak
  if(q===skip)continue
  const v=iou(p,q)
  if(!v)continue
  const delta=v-iou(b,q),prob=1/(1+Math.exp(-q.score)),g=Math.max(0,delta)*v
  const dy=(q.y+q.h-p.y-p.h)/p.h,dt=(p.y-q.y)/p.h
  const dx=(q.x+q.w*.5-p.x-p.w*.5)/p.w,s=prob*Math.exp(-4*dx*dx)
  if(v>u){u=v;best=v*q.score;diff=delta}
  mass+=g*prob
  if(delta>0){
   vote=Math.max(vote,g*prob)
   feet=Math.max(feet,s*Math.exp(-40*dy*dy))
   head=Math.max(head,s*Math.exp(-40*dt*dt))
   high=Math.max(high,q.score)
  }
 }
 return [u,best,diff,vote,Math.log1p(mass),feet,head,high]
}

function features24(p,b,u,n,w,h,tag,streams){
 const m=Math.max(p.h,b.h),r=Math.max(p.w,b.w)
 const dx=Math.abs(p.x+p.w*.5-b.x-b.w*.5)/r
 const top=(p.y-b.y)/m,foot=(p.y+p.h-b.y-b.h)/m
 const dh=Math.log(p.h/b.h),dw=Math.log(p.w/b.w)
 const edge=q=>Math.min(q.x,w-q.x-q.w)/q.w,vert=q=>Math.min(q.y,h-q.y-q.h)/q.h
 const area=u*(p.w*p.h+b.w*b.h)/(1+u)
 const out=[u,dx,top,foot,Math.abs(top),Math.abs(foot),dh,dw,Math.abs(dh),Math.abs(dw),
  Math.log(p.w/p.h),Math.log(b.w/b.h),Math.log(p.h/h),Math.log(p.h),Math.abs((p.x+p.w*.5)/w-.5),(p.y+p.h)/h,
  dx*Math.exp(-40*foot*foot),dx*Math.exp(-40*top*top),area/(p.w*p.h),area/(b.w*b.h),
  Math.min(edge(p),.4),Math.min(vert(p),.4),Math.min(edge(b),.4),Math.min(vert(b),.4),
  +(edge(p)<.02),+(vert(p)<.02),+(edge(b)<.02),+(vert(b)<.02),
  Math.log1p(n),p.score,b.score,p.score-b.score,+(tag===1),+(tag>=2)]
 for(const stream of streams)out.push(...stream24(p,b,stream,p))
 return out
}

// Called after verification. boxes includes the low-scoring original detector boxes.
// evidence has A, B, local A and (unused) fine. detail contains raw detail margins.
function overlap24(w,h,boxes,evidence,detail,kept,minimum,bytes){
 if(bytes.length!==85)throw Error('Invalid overlap classifier')
 const view=new DataView(bytes.buffer,bytes.byteOffset,85)
 const base=boxes.filter(b=>b.score>=.7),strong=kept.filter(b=>b.score>=.7)
 if(!base.length||!strong.length)return []
 const streams=[...evidence.slice(0,3),boxes.filter(b=>b.score<.7),detail]
 const cut=Math.log(bytes[82]/(100-bytes[82])),extra=[],found=[]
 for(const [i,tag] of [[0,0],[2,1],[1,2]])for(const {b:p} of evidence[i]){
  let u=0,b
  for(const q of base){
   const v=iou(p,q)
   if(v>u){u=v;b=q}
  }
  if(u<minimum||u>=bytes[83]/100)continue
  const x=features24(p,b,u,base.length,w,h,tag,streams)
  let sum=0
  for(let k=0;k<x.length;k++)sum+=x[k]*view.getInt8(k)
  const z=sum*view.getFloat32(74,true)+view.getFloat32(78,true)
  if(z<cut)continue
  let anchor,match=0
  for(const q of strong){
   const v=iou(b,q)
   if(v>match){match=v;anchor=q}
  }
  if(match<bytes[84]/100||strong.some(q=>q!==anchor&&iou(q,p)>=minimum))continue
  extra.push({p,z})
 }
 for(const {p,z} of extra.sort((a,b)=>b.z-a.z))
  if(!found.some(q=>iou(q,p)>=minimum))found.push({...p,score:.7+(z-cut)})
 return found
}
// Reconstruct two branches from the base detector and the packed deltas.
function alternateGrids(bytes,deltas){
 const {raw}=expandDetector(bytes)
 function grid(data,start,affine,ref){
  const a=ref.slice()
  const pos=unpackCodes(data,a,start)
  if(data.length-pos!==a.length-affine)throw Error('Invalid grid suffix')
  a.set(data.subarray(pos),affine)
  return a
 }
 // The two learned suffixes are more similar to one another. Their
 // affine parameters are still absolute values in each block.
 const a=grid(deltas.subarray(0,312),1269,1941,raw)
 const b=grid(deltas.subarray(312),837,1909,a)
 return [new GridNet(a),new GridNet(b)]
}

function needsFine(model,boxes){
 let count=0
 for(const b of boxes)if(b.score>=.7&&++count>=model.config[26])return true
 return false
}

// Count only levels large enough to produce cells. The CPU consumes each
// level immediately, while WebGPU batches the same levels in scan order.
function* photoLevels(cfg,p,w,h,useFine,gpu=false){
 const f=integral(p,w,h)
 let level=0
 for(let s=cfg[0]/10;s<h/8;s*=cfg[1]/100){
  const g=layer(f,w,h,s,p,0,0,0,0,gpu)
  if(g.U<9||g.V<15)continue
  yield {g,s,extra:useFine&&level<cfg[27]}
  level++
 }
}

function photoPyramid(model,p,w,h,useFine,gpu=false){
 return Array.from(photoLevels(model.config,p,w,h,useFine,gpu))
}

// Keep the standalone scan signature used by training scripts.
function scanPyramid(grids,p,w,h,cfg,fine){
 const raw=[[],[],[]]
 for(const {g,s,extra} of photoLevels(cfg,p,w,h,!!fine)){
  const [a,b,c]=grids[0].pair(g,grids[1],extra?fine:null)
  if(c)raw[2].push(...cells(c,g.U,s,0,0,1,cfg[17]/100))
  raw[0].push(...cells(a,g.U,s,0,0,1,cfg[17]/100))
  raw[1].push(...cells(b,g.U,s,0,0,1,cfg[15]/100))
 }
 return raw
}

function scaleScore(x,weights){
 const view=new DataView(weights.buffer,weights.byteOffset,165)
 let i=0,z=view.getFloat32(161,true)
 for(const [end,at] of [[45,153],[153,157]]){
  let sum=0
  for(;i<end;i++)sum+=x[i]*view.getInt8(i)
  z+=sum*view.getFloat32(at,true)
 }
 return z
}

function mergeScale(base,candidates,overlap){
 const found=[]
 for(const b of candidates.sort((a,b)=>b.score-a.score)){
  if(!found.some(e=>iou(b,e)>=overlap))found.push(b)
 }
 // Keep the original weak detections available when lowering the cutoff.
 return base.filter(b=>b.score>=.7||!found.some(e=>iou(b,e)>=overlap))
   .concat(found).sort((a,b)=>b.score-a.score)
}

// Raise the head bonus gradually for close-ups. Relax the small-person
// margin where other detections already support a group in the scene.
function distanceTerms(c,b,h,count){
 const clip=v=>Math.max(0,Math.min(1,v))
 const near=clip((b.h/h-c[19]/100)*c[20])
 const small=clip((c[22]-b.h)/c[23])
 const group=clip(Math.log1p(count)-c[24]/100)
 return [c[5]/100+c[18]/100*near,c[21]/100*small*group]
}

// Reuse the original detector at the finest scales in group photos.
// The last feature is the same bounded head-and-shoulder score as in A/B.
function fineScore(x,view,c,head){
 let sum=0
 for(let i=0;i<45;i++)sum+=x[i]*view.getInt8(i)
 sum+=Math.max(0,Math.min(c[7],head-c[6]/100))*view.getInt8(45)
 return sum*view.getFloat32(46,true)+view.getFloat32(50,true)+(c[28]+c[29]*x[17])/100
}

function scaleAdditions(model,p,w,h,boxes,verify=true,empty=[],detail=[],providedStreams=null){
 const {config:c,person,grids,rank,headWeights}=model
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 const streams=providedStreams??scanPyramid(grids,p,w,h,c,needsFine(model,base)?person.net:null)
 const candidates=[],pyramids=[]
 const [group,cap,nms,penalty]=model.peaks
 let finePeaks=[]
 function rankPeaks(i,peaks,output,protectedBoxes,margin){
  for(const peak of peaks){
   const b=peak.b
   if(base.some(a=>iou(a,b)>=overlap)||protectedBoxes.some(a=>iou(a,b)>=overlap))continue
   const x=peakVector(p,w,h,b,peak,peaks,base,true)
   if(i===2){
    const z=fineScore(x,model.fine,c,headLikelihood(p,w,h,b,headWeights))
    if(z>=0)output.push({...b,score:.7+z})
    continue
   }
   const [gain,bonus]=distanceTerms(c,b,h,base.length)
   let z=scaleScore(x,rank[i])+c[i?16:4]/100+bonus-margin
   // A hidden head never reduces the score.
   if(z<-gain*c[7])continue
   if(gain){
    const head=headLikelihood(p,w,h,b,headWeights)
    z+=gain*Math.max(0,Math.min(c[7],head-c[6]/100))
   }
   if(z>=0)output.push({...b,score:.7+z})
  }
 }
 for(const [i,raw] of streams.entries()){
  const count=i===1&&base.length>=group?cap:c[14]
  const peaks=scalePeaks(person,p,w,h,raw,c[12],c[13],count)
  if(i<2)pyramids.push(peaks)
  else finePeaks=peaks
  rankPeaks(i,peaks,candidates,[],0)
 }
 const accepted=new Set(base),source=new Map()
 const found=mergeScale(boxes,candidates,overlap).map(b=>{
  if(!accepted.has(b))return b
  const voted=voteSize(b,pyramids,w,h,overlap,c[25])
  if(verify)source.set(voted,b)
  return voted
 })
 // Reuse A's cells to find distinct peaks lost during averaging. Never
 // replace a detection already accepted at the default threshold.
 const local=scalePeaks(person,p,w,h,streams[0],c[12],c[13],c[14],nms/100)
 const extra=[]
 rankPeaks(0,local,extra,found.filter(b=>b.score>=.7),penalty/100)
 let merged=mergeScale(found,extra,overlap)
 if(!base.length&&empty.length){
  // Keep the first pass fixed. mergeScale also removes the original
  // weak boxes replaced by the new candidates at lower display cutoffs.
  const accepted=merged.filter(b=>b.score>=.7)
  const add=empty.filter(b=>!accepted.some(a=>iou(a,b)>=overlap))
  if(add.length)merged=mergeScale(merged,add,overlap)
 }
 if(!verify)return merged
 const evidence=[...pyramids,local,finePeaks]
 if(detail.length&&(verify==='support'||base.length>=model.scene[0])){
  const add=peers22(model,p,w,h,base,evidence,detail,merged,model.peerWeights,verify==='support'?null:model.scene)
  if(add.length)merged=mergeScale(merged,add,overlap)
 }
 const kept=merged.filter(b=>
  !source.has(b)||keepBase(model,p,w,h,source.get(b),base,evidence,verify==='support'))
 if(verify==='support')return kept
 const pairs=overlap24(w,h,boxes,evidence,detail,kept,overlap,model.pair)
 return pairs.length?mergeScale(kept,pairs,overlap):kept
}

// Both video engines use the same scales, crop and branch selection.
// The CPU consumes levels one at a time. WebGPU batches all valid levels.
function videoPyramid(model,p,w,h,crowds,emit,gpu=false){
 const c=model.config,f=integral(p,w,h)
 let level=0
 function collect(g,s,oy=0){
  if(g.U>=9&&g.V>=15)emit(g,s,oy,crowds&&level++%model.video[0]===0)
 }
 for(const s of [c[8]/10,c[9]/10]){
  if(s>=h/9.6)continue
  const oy=Math.max(0,Math.floor(c[10]/100*h/s)-5)
  const end=Math.min(Math.ceil(c[11]/100*h/s)+10,Math.ceil(h/s)+4)
  collect(layer(f,w,h,s,p,0,oy,0,end-oy,gpu),s,oy)
 }
 for(let s=6;s<h/9.6;s*=1.18)collect(layer(f,w,h,s,p,0,0,0,0,gpu),s)
}

// A and the base network have identical first three convolutions.
function smallVideo(model,p,w,h,limit,crowds){
 const raw=[],aux=[],net=model.person.net,a=model.grids[0]
 videoPyramid(model,p,w,h,crowds,(g,s,oy,extra)=>{
  let b
  if(extra){
   let z
   if(!!net.wasm===!!a.wasm){
    const pair=net.forward(g.m,g.U,g.V,0,null,a)
    b=pair[0];z=pair[2]
   }else{b=net.run(g);z=a.run(g)}
   aux.push(...cells(z,g.U,s,0,oy,1,model.config[17]/100))
  }else b=net.run(g)
  raw.push(...cells(b,g.U,s,0,oy))
 })
 return videoBoxes(model,p,w,h,limit,crowds,raw,aux)
}
function videoBoxes(model,p,w,h,limit,crowds,raw,aux){
 const {config:c,person:net}=model,[,minimum,margin]=model.video
 const boxes=net.combine([voteRank(net,raw,p,w,h,-1.7,true)],h,-Infinity)
 const base=boxes.filter(b=>b.score>=.7),overlap=c[2]/100
 if(!crowds||base.length<minimum)return boxes.filter(b=>b.score>=limit)
 const peaks=scalePeaks(net,p,w,h,aux,c[12],c[13],c[14])
 const add=[]
 for(const peak of peaks){
  const b=peak.b
  if(base.some(e=>iou(e,b)>=overlap))continue
  const x=peakVector(p,w,h,b,peak,peaks,base,true)
  const [gain,bonus]=distanceTerms(c,b,h,base.length)
  let z=scaleScore(x,model.rank[0])+c[4]/100+bonus
  if(z< -gain*c[7]-margin/100)continue
  const head=headLikelihood(p,w,h,b,model.headWeights)
  z+=gain*Math.max(0,Math.min(c[7],head-c[6]/100))
  if(z>=0)add.push({...b,score:.7+z})
  else if(z>=-margin/100){
   // Near the cutoff require agreement with a weak primary detection.
   let best=0,peer
   for(const e of boxes)if(e.score<.7){
    const u=iou(b,e)
    if(u>=overlap&&u+e.score>best){peer=e;best=u+e.score}
   }
   if(best>=.7&&!base.some(e=>iou(e,peer)>=overlap))
    add.push({...peer,score:.7+z+margin/100})
  }
 }
 return mergeScale(boxes,add,overlap).filter(b=>b.score>=limit)
}
// WebGPU for photos, paused frames and live video. Group pyramid levels
// into bounded batches. A video frame uses one submission and readback.
// One invocation computes all 16 channels at one spatial position.
const videoKernel=`
struct Tile {
  src: u32, dst: u32, width: u32, first: u32,
  count: u32, coeff: u32, kw: u32, dilation: u32,
}
@group(0) @binding(0) var<storage,read> tiles: array<Tile>;
@group(0) @binding(1) var<storage,read> weights: array<vec4f>;
@group(0) @binding(2) var<storage,read> inputGrid: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> outputGrid: array<vec4f>;
fn silu(x: vec4f) -> vec4f { return x / (vec4f(1.0) + exp(-x)); }
@compute @workgroup_size(64)
fn convolve(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let y = cell / (t.width + 1u - t.kw);
  let origin = t.src + cell + y * (t.kw - 1u);
  var i = t.coeff;
  var a = weights[i];
  var b = weights[i+1u];
  var c = weights[i+2u];
  var d = weights[i+3u];
  i += 4u;
  for (var row = 0u; row < 3u; row++) {
    let line = 4u * (origin + row * t.dilation * t.width);
    for (var k = 0u; k < 4u * t.kw; k++) {
      let v = inputGrid[line+k];
      a += v.x * weights[i];     b += v.x * weights[i+1u];
      c += v.x * weights[i+2u];  d += v.x * weights[i+3u];
      a += v.y * weights[i+4u];  b += v.y * weights[i+5u];
      c += v.y * weights[i+6u];  d += v.y * weights[i+7u];
      a += v.z * weights[i+8u];  b += v.z * weights[i+9u];
      c += v.z * weights[i+10u]; d += v.z * weights[i+11u];
      a += v.w * weights[i+12u]; b += v.w * weights[i+13u];
      c += v.w * weights[i+14u]; d += v.w * weights[i+15u];
      i += 16u;
    }
  }
  let dst = 4u * (t.dst + cell);
  outputGrid[dst] = silu(a);
  outputGrid[dst+1u] = silu(b);
  outputGrid[dst+2u] = silu(c);
  outputGrid[dst+3u] = silu(d);
}`

// Produce one angle/magnitude pair per subpixel, then gather up to 9 x 9
// contributions per cell in raster order. No floating-point atomics.
// The last six channels are sampled on the CPU with the original rounding.
const videoHog=`
struct Tile {
  src: u32, dst: u32, width: u32, first: u32,
  count: u32, height: u32, pad1: u32, pad2: u32,
}
@group(0) @binding(0) var<storage,read> tiles: array<Tile>;
@group(0) @binding(1) var<storage,read_write> grid: array<f32>;
@group(0) @binding(2) var<storage,read_write> grad: array<vec2f>;
@group(0) @binding(3) var<storage,read_write> hist: array<vec4f>;

@compute @workgroup_size(64)
fn gradient(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let k = t.first * 25u + group.y * 64u + lane;
  if (k >= t.count * 25u) { return; }
  let w = t.width * 5u;
  let x = k % w;
  let y = k / w;
  if (x < 2u || y < 2u || x + 3u >= w || y + 3u >= t.height * 5u) { return; }
  let i = t.src + k;
  let dx = grid[i+1u] - grid[i-1u];
  let dy = grid[i+w] - grid[i-w];
  let mag = length(vec2f(dx,dy));
  var v = vec2f(0.0);
  if (mag >= 1.0) {
    v = vec2f(mag, atan2(dy,dx) * 2.54647908947 + 8.0);
  }
  grad[t.dst * 25u + k] = v;
}

@compute @workgroup_size(64)
fn histogram(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let x = cell % t.width * 5u + 2u;
  let y = cell / t.width * 5u + 2u;
  let w = t.width * 5u;
  var bins: array<f32,8>;
  let end = min(y + 5u,t.height * 5u - 3u);
  let right = min(x + 5u,w - 3u);
  for (var j = max(6u,y) - 4u; j < end; j++) {
    let wy = 1.0 - abs(f32(j)-f32(y)) * 0.2;
    for (var i = max(6u,x) - 4u; i < right; i++) {
      let v = grad[t.dst * 25u + j * w + i];
      let s = v.x * (1.0 - abs(f32(i)-f32(x)) * 0.2) * wy;
      let b = u32(v.y);
      let f = fract(v.y);
      bins[b & 7u] += s * (1.0-f);
      bins[(b+1u) & 7u] += s * f;
    }
  }
  let out = 3u * (t.dst + cell);
  let a = vec4f(bins[0],bins[1],bins[2],bins[3]);
  let b = vec4f(bins[4],bins[5],bins[6],bins[7]);
  hist[out] = a;
  hist[out+1u] = b;
  hist[out+2u] = vec4f(dot(a,a)+dot(b,b));
}

fn blockNorm(t: Tile, cell: u32) -> f32 {
  if ((cell+1u) % t.width == 0u || cell+t.width >= t.count) { return 0.0; }
  let i = (t.dst+cell) * 3u + 2u;
  let k = i + 3u*t.width;
  return inverseSqrt(2000.0 + hist[i].x + hist[i+3u].x + hist[k].x + hist[k+3u].x);
}

@compute @workgroup_size(64)
fn normalizeGrid(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let t = tiles[group.x];
  let cell = t.first + lane;
  if (cell >= t.count) { return; }
  let i = (t.dst+cell)*3u;
  let k = (t.dst+cell)*16u;
  var mul = vec4f(0.0);
  if (cell > t.width && cell + t.width + 1u < t.count) {
    mul = vec4f(blockNorm(t,cell),blockNorm(t,cell-1u),
                blockNorm(t,cell-t.width),blockNorm(t,cell-t.width-1u));
  }
  for (var j = 0u; j < 8u; j++) {
    let bins = min(vec4f(0.25),hist[i+j/4u][j%4u]*mul);
    let m = floor(0.5+127.0*(bins.x+bins.y+bins.z+bins.w));
    grid[k+j] = (m-${shifts[0]}.0)/${divisors[0]}.0;
  }
  let magnitude = 34.0 * log(1.0 + sqrt(hist[i+2u].x) / 8.0);
  grid[k+8u] = (min(255.0,floor(0.5+magnitude))-${shifts[8]}.0)/${divisors[8]}.0;
}`

// Each layer starts with a bias vector. Pad the 15-channel HOG input to
// 16 channels so every layer can use the same aligned vector operations.
function videoCoefficients(model){
 const layers=model.person.net.conv.concat(model.grids[0].conv.slice(3),model.grids[1].conv.slice(2))
 const data=new Float32Array(layers.reduce((n,l)=>n+16+3*l.kw*256,0))
 let i=0
 const offsets=layers.map(({c,kw,weights,bias})=>{
  const index=i/4
  data.set(bias,i);i+=16
  for(let j=0;j<3*kw;j++){
   data.set(weights.subarray(j*c*16,(j+1)*c*16),i)
   i+=256
  }
  return index
 })
 return {data,offsets,layers}
}

// A holds the input and layer 2, B layers 1 and 3. Reuse the gradient
// buffer for layer 4 so the two shared layers survive all three branches.
// The primary and A branches also share layer 3. Only the extra photo
// scan needs branch B, and only its finest levels may use all three.
function videoPlan(levels,kernels,alignment,alternate=false){
 let capacity=0,outputs=0
 const grids=levels.map(({g:{U,V},extra})=>{
  const grid={offset:capacity,extra,U,V}
  capacity+=U*V
  return grid
 })
 const tiles=[],passes=[]
 for(const {offset,U,V} of grids){
  for(let start=0;start<U*V;start+=64)
   tiles.push(capacity*16+offset*25,offset,U,start,U*V,V,0,0)
 }
 const hogSize=tiles.length*4
 for(let i=0;i<(alternate?10:7);i++){
  const {kw,d}=kernels.layers[i],final=i===4||i===6||i===9
  const layer=i<5?i:i<7?i-2:i-5
  while((tiles.length*4)%alignment)tiles.push(0)
  const offset=tiles.length*4
  for(const g of grids){
   if(!g.extra&&(alternate?(i===3||i===4):i>=5))continue
   const width=g.U-2*layer,height=g.V-(layer===4?10:2*layer)
   const count=(width+1-kw)*(height-2*d)
   let dst=g.offset
   if(final){
    dst=outputs;outputs+=count
    if(i===4)g.base=dst
    else if(i===6)g.aux=dst
    else g.side=dst
   }
   for(let start=0;start<count;start+=64)
    tiles.push(g.offset,dst,width,start,count,kernels.offsets[i],kw,d)
  }
  const size=tiles.length*4-offset
  if(size)passes.push({offset,size,src:final?5:layer%2,dst:final?2:layer===3?5:1-layer%2})
 }
 return {capacity,outputs,grids,passes,hogSize,tiles:new Uint32Array(tiles)}
}

class VideoGPU{
 constructor(model,{allowSoftware=false}={}){
  this.allowSoftware=allowSoftware
  this.model=model
 }
 async initialize(){
  if(!globalThis.navigator?.gpu)throw Error('WebGPU unavailable')
  const adapter=await navigator.gpu.requestAdapter()
  if(!adapter)throw Error('WebGPU adapter unavailable')
  if(!this.allowSoftware&&(adapter.info?.isFallbackAdapter||adapter.isFallbackAdapter))
   throw Error('Only software WebGPU is available')
  const device=this.device=await adapter.requestDevice()
  device.lost.then(()=>{this.lost=true})
  device.addEventListener('uncapturederror',()=>{this.lost=true})
  const cnn=device.createShaderModule({code:videoKernel})
  const hog=device.createShaderModule({code:videoHog})
  const [pipeline,...preprocess]=await Promise.all(
   ['convolve','gradient','histogram','normalizeGrid'].map((entryPoint,i)=>
    device.createComputePipelineAsync({layout:'auto',compute:{module:i?hog:cnn,entryPoint}})))
  this.pipeline=pipeline
  this.preprocess=preprocess
  const kernels=this.kernels=videoCoefficients(this.model)
  this.weights=this.upload(kernels.data)
 }
 upload(data){
  const b=this.device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true})
  new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength))
  b.unmap()
  return b
 }
 clear(){
  if(!this.buffers)return
  for(const b of this.buffers)b.destroy()
  this.buffers=null
 }
 destroy(){
  this.lost=true
  this.clear()
  this.device?.destroy()
 }
 prepare(levels,key,alternate){
  if(key!==null&&this.buffers&&this.key===key)return this.plan
  this.clear()
  const device=this.device,usage=GPUBufferUsage
  const plan=videoPlan(levels,this.kernels,device.limits.minStorageBufferOffsetAlignment,alternate)
  const {capacity,outputs,tiles,passes}=plan
  const buffer=(size,usage)=>device.createBuffer({size,usage})
  const inputs=capacity*64,bytes=outputs*64
  const a=buffer(inputs+capacity*25*4,usage.STORAGE|usage.COPY_DST)
  const b=buffer(inputs,usage.STORAGE)
  const out=buffer(bytes,usage.STORAGE|usage.COPY_SRC)
  const read=buffer(bytes,usage.MAP_READ|usage.COPY_DST)
  const tasks=this.upload(tiles)
  const grad=buffer(capacity*25*8,usage.STORAGE)
  const buffers=this.buffers=[a,b,out,read,tasks,grad]
  // Scratch B holds the histogram until the first convolution overwrites it.
  const binding=[{buffer:tasks,offset:0,size:plan.hogSize},{buffer:a},{buffer:grad},{buffer:b}]
  const preprocess=this.preprocess.map((pipeline,i)=>{
   const indices=[[0,1,2],[0,2,3],[0,1,3]][i]
   const entries=indices.map(k=>({binding:k,resource:binding[k]}))
   return {pipeline,group:device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries})}
  })
  for(const pass of passes){
   pass.group=device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[
    {binding:0,resource:{buffer:tasks,offset:pass.offset,size:pass.size}},
    {binding:1,resource:{buffer:this.weights}},
    {binding:2,resource:{buffer:buffers[pass.src]}},
    {binding:3,resource:{buffer:buffers[pass.dst]}}
   ]})
  }
  this.key=key
  return this.plan={...plan,bytes,preprocess,input:new Float32Array(capacity*41)}
 }
 async evaluate(levels,key,alternate=false){
  const device=this.device
  const plan=this.prepare(levels,key,alternate)
  const {input,passes,grids,bytes}=plan
  for(let i=0;i<levels.length;i++){
   const {m,g}=levels[i].g
   input.set(g,plan.capacity*16+grids[i].offset*25)
   for(let j=0,k=grids[i].offset*16;j<m.length;j+=15,k+=16)
    for(let c=9;c<15;c++)input[k+c]=(m[j+c]-shifts[c])/divisors[c]
  }
  const [a,,out,read]=this.buffers
  device.queue.writeBuffer(a,0,input)
  const encoder=device.createCommandEncoder()
  const pass=encoder.beginComputePass()
  for(const [i,step] of plan.preprocess.entries()){
   pass.setPipeline(step.pipeline)
   pass.setBindGroup(0,step.group)
   pass.dispatchWorkgroups(plan.hogSize/32,i===0?25:1)
  }
  pass.setPipeline(this.pipeline)
  for(const task of passes){
   pass.setBindGroup(0,task.group)
   pass.dispatchWorkgroups(task.size/32)
  }
  pass.end()
  encoder.copyBufferToBuffer(out,0,read,0,bytes)
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const result=[[],[],[]],{person,config,grids:nets}=this.model
  try{
   if(this.lost)throw Error('WebGPU device lost')
   const features=new Float32Array(read.getMappedRange())
   for(let i=0;i<grids.length;i++){
    const {U,V,base,aux,side}=grids[i],{s,ox=0,oy=0}=levels[i]
    function append(branch,net,start,limit){
     if(start===undefined)return
     const z=net.project(features,start*16,U-8,V-14)
     result[branch].push(...cells(z,U,s,ox,oy,1,limit))
    }
    append(alternate?2:0,person.net,base,alternate?config[17]/100:undefined)
    append(alternate?0:1,nets[0],aux,config[17]/100)
    append(1,nets[1],side,config[15]/100)
   }
  }finally{read.unmap()}
  return result
 }
 // All photo views receive their original crop, origin and resolution.
 // Limit simultaneous allocations on mobile. A very large individual
 // level can occupy a batch by itself. Keep level order for tied scores.
 async scanPhoto(levels,alternate){
  const result=[[],[],[]]
  let batch=[],count=0
  const flush=async()=>{
   const streams=await this.evaluate(batch,null,alternate)
   for(let j=0;j<3;j++)result[j].push(...streams[j])
   batch=[];count=0
  }
  for(const item of levels){
   const {U,V}=item.g
   if(U<9||V<15)continue
   if(count&&count+U*V>65536)await flush()
   count+=U*V
   batch.push(item)
  }
  if(count)await flush()
  return alternate?result:result[0]
 }
 async photo(p,w,h,{threshold=.7,minHeight=64,extended=true,verify=true}={}){
  if(!(minHeight>=24))throw Error('Invalid minimum height')
  return this.process(p,w,h,async()=>{
   const steps=this.model.photoViews(p,w,h,threshold,minHeight,extended,verify,true)
   let next=steps.next()
   while(!next.done){
    const view=next.value
    const levels=view.alternate?photoLevels(this.model.config,p,w,h,view.useFine,true):viewLevels(view,true)
    const raw=await this.scanPhoto(levels,!!view.alternate)
    next=steps.next(raw)
   }
   return next.value
  })
 }
 async run(p,w,h,{threshold=.7,crowds=true}={}){
  return this.process(p,w,h,async()=>{
   const levels=[]
   videoPyramid(this.model,p,w,h,crowds,(g,s,oy,extra)=>levels.push({g,s,oy,extra}),true)
   if(!levels.length)return []
   const [raw,aux]=await this.evaluate(levels,w+'x'+h+':'+crowds)
   return videoBoxes(this.model,p,w,h,threshold,crowds,raw,aux)
  })
 }
 async process(p,w,h,compute){
  if(this.busy||this.lost)throw Error('WebGPU detector unavailable')
  if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>1080||h>1080||p.length!==4*w*h)
   throw Error('Invalid frame size')
  this.busy=true
  try{
   if(!this.pipeline)await this.initialize()
   const device=this.device
   device.pushErrorScope('validation')
   device.pushErrorScope('out-of-memory')
   try{return await compute()}
   finally{
    const errors=await Promise.all([device.popErrorScope(),device.popErrorScope()])
    if(errors.some(Boolean)||this.lost)throw Error('WebGPU computation failed')
   }
  }catch(error){
   this.destroy()
   throw error
  }finally{this.busy=false}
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

// v25 stores every detector field in one adaptive stream.
// Coordinates use the top-left pixel origin.
class TinyVision{
 constructor(input){
  if(!(input instanceof Uint8Array)||input.length!==4805)throw Error('Invalid TinyVision weights')
  const bytes=expand25(input)
  // A second person must have independent support and a retained neighbour.
  const pair=this.pair=bytes.subarray(5249,5334)
  const pairView=new DataView(pair.buffer,pair.byteOffset,pair.byteLength)
  if(!Number.isFinite(pairView.getFloat32(74,true))||pairView.getFloat32(74,true)<=0||
     !Number.isFinite(pairView.getFloat32(78,true))||!pair[82]||pair[82]>=100||
     !pair[83]||pair[83]>=100||!pair[84]||pair[84]>100)
   throw Error('Invalid overlap settings')
  // Video A-grid level stride, minimum group size, and agreement margin.
  const video=this.video=bytes.subarray(5246,5249)
  if(!video[0]||!video[1]||video[2]>100)throw Error('Invalid video settings')
  // Minimum number of base detections and shared cutoff for the
  // small-person and weak-evidence checks at the standard setting.
  const scene=this.scene=bytes.subarray(5244,5246)
  if(!scene[0]||!scene[1]||scene[1]>=100)throw Error('Invalid scene settings')
  const c=this.coverage=bytes.subarray(2260,3045)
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
  this.person=new BodyDetector(bytes.subarray(0,2260))
  this.grids=alternateGrids(bytes,bytes.subarray(3045,4201))
  this.rank=[bytes.subarray(4201,4366),bytes.subarray(4366,4531)]
  this.headWeights=bytes.subarray(4531,4903)
  this.config=bytes.subarray(4903,4933)
  const v=this.config
  if(v[0]<25||v[1]<110||!v[2]||v[2]>100||!v[3]||v[3]>120||
     v[8]<25||v[9]<25||v[10]>=v[11]||v[11]>100||!v[12]||!v[13]||!v[14]||v[14]>64||v[15]<135||v[17]<135)
   throw Error('Invalid scale settings')
  if(!v[20]||!v[23]||v[19]>100)throw Error('Invalid distance settings')
  if(v[25]>64||!v[26]||!v[27]||v[27]>8)throw Error('Invalid group settings')
  this.fine=new DataView(bytes.buffer,bytes.byteOffset+4933,54)
  const scale=this.fine.getFloat32(46,true)
  if(!Number.isFinite(scale)||scale<=0||!Number.isFinite(this.fine.getFloat32(50,true)))
   throw Error('Invalid fine classifier scale')
  const peaks=this.peaks=bytes.subarray(4987,4991)
  if(!peaks[0]||peaks[1]<v[14]||peaks[1]>64||!peaks[2]||peaks[2]>100||peaks[3]>100)
   throw Error('Invalid peak settings')
  const classifier=bytes.subarray(4991,5134)
  this.verifier=new DataView(classifier.buffer,classifier.byteOffset,143)
  // Rank coefficients now decode directly to int8. Their trailing affine
  // parameters still require positive scales and a finite bias.
  for(const block of [...this.rank,this.headWeights,classifier]){
   const n=block===classifier?8:12
   const view=new DataView(block.buffer,block.byteOffset+block.length-n,n)
   for(let i=0;i<n;i+=4){
    const v=view.getFloat32(i,true)
    if(!Number.isFinite(v)||(i<n-4&&v<=0))throw Error('Invalid classifier scale')
   }
  }
  const guard=this.guard=bytes.subarray(5134,5141)
  const margin=bytes[5141]
  if(!margin||margin>40)throw Error('Invalid empty-scene margin')
  this.emptyMargin=margin/100
  const peer=this.peerWeights=bytes.subarray(5142,5244)
  const pd=new DataView(peer.buffer,peer.byteOffset,102)
  const step=pd.getFloat32(84,true)
  if(!(step>0)||!Number.isFinite(step)||!Number.isFinite(pd.getFloat32(88,true))||
     peer[92]<24||peer[93]>100||!peer[94]||!peer[95]||peer[95]>=100||
     !peer[96]||peer[96]>=100||peer[97]>100||!peer[98]||!peer[99]||!peer[100]||!peer[101])
   throw Error('Invalid peer settings')
  if(!guard[0]||guard[0]>100||!guard[1]||guard[1]>=100||guard[2]>100||guard[3]<70||guard[4]<24||!guard[5]||!guard[6]||guard[6]>=100)
   throw Error('Invalid verification settings')
  this.tracker=new Tracker()
 }
 reset(){this.tracker.reset()}
 run(p,w,h,{people=true,threshold=.7,minHeight=64,time=null,fast=false,crowds=true,extended=!fast,verify=true}={}){
  if(p.length!==w*h*4||w<1||h<1||!(minHeight>=24))throw Error('Invalid input')
  let a=[]
  if(people){
   if(fast&&!extended&&minHeight===64)a=smallVideo(this,p,w,h,threshold,crowds)
   else if(!fast)a=runViews(this.person,this.photoViews(p,w,h,threshold,minHeight,extended,verify))
   else a=this.person.detect(p,w,h,threshold,minHeight,fast,extended?this.coverage:null)
  }
  return time===null?a:this.tracker.update(a,time)
 }
 // A photo (including a paused frame) has more views than a playing frame.
 // Only grid inference crosses the CPU/GPU boundary. All decisions about
 // which views to open, the thresholds and merging use this same code.
 *photoViews(p,w,h,threshold,minHeight,extended,verify,gpu=false){
  if(!extended||minHeight>64||minHeight>h||w*h>this.config[3]*10000)
   return yield* this.person.views(p,w,h,threshold,minHeight,false,extended?this.coverage:null)
  const empty=[],detail=[]
  const boxes=yield* this.person.views(p,w,h,-Infinity,minHeight,false,this.coverage,(b,z)=>{
   if(z>=-this.emptyMargin)empty.push({...b,score:.7+(z+this.emptyMargin)})
  },verify?(b,z)=>detail.push({...b,score:z}):null)
  const streams=gpu?yield {alternate:true,useFine:needsFine(this,boxes)}:null
  return scaleAdditions(this,p,w,h,boxes,verify,empty,detail,streams).filter(b=>b.score>=threshold)
 }
}
TinyVision.VideoGPU=VideoGPU
if(typeof module!=='undefined'&&module.exports)module.exports=TinyVision
