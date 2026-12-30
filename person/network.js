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
   // Every output grid cell has 16 channels. Run adjacent activations
   // independently without changing the Float32 rounding point.
   for(let i=dst,end=i+u*v*16;i<end;i+=2){
    const x=a[i],y=a[i+1]
    const ex=Math.exp(-x),ey=Math.exp(-y)
    a[i]=x/(1+ex);a[i+1]=y/(1+ey)
   }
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
