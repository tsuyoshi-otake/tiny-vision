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
 run(grid,observe){
  return this.forward(grid.m,grid.U,grid.V,0,null,null,observe)
 }
 // The two pyramid models have identical first and second convolutions.
 // Either companion can be missing.
 // SIMD and scalar accumulation can round differently, so never mix them.
 // Optional third head shares layer three with the first head as well.
 pair(grid,other,fine,observe){
  if(fine&&(fine===this||fine===other||other===this||
      !!fine.wasm!==!!this.wasm||(other&&!!this.wasm!==!!other.wasm)))
   return [this.run(grid),other?.run(grid,observe),fine.run(grid)]
  if(!other&&!fine)return [this.run(grid)]
  if(other&&(other===this||!!this.wasm!==!!other.wasm))return [this.run(grid),other.run(grid,observe)]
  return this.forward(grid.m,grid.U,grid.V,0,other,fine,null,observe)
 }
 forward(m,W,H,first,other,fine,observe,observeB){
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
   if(layer===1&&other)second=other.forward(a.subarray(src,src+W*H*16),W,H,2,null,null,observeB)
   if(layer===2&&fine)third=fine.forward(a.subarray(src,src+W*H*16),W,H,3)
  }
  if(observe)observe(a.subarray(src,src+16*W*H),W,H)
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
