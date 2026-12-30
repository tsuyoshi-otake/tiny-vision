// One adaptive rANS stream for the v20 parameters. The last four guard
// bytes are literal and editable. The checksum covers the other 4,973
// expanded bytes. It catches accidental corruption, not malicious changes.
function checksum21(a){
 let crc=-1
 for(let p=0;p<a.length-4;p++){
  crc^=a[p]
  for(let j=0;j<8;j++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
 }
 return ~crc>>>0
}

// Reconstruct the canonical v20 frequency allocation and payload from
// the decoded kernel symbols. This avoids storing three redundant tables.
function restore21(codes,dst){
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

// The build encoder uses this same field order with a reader for the old
// kernels. During inference only the decoder callbacks are active.
function fields21(model,bits,symbol,end,readGrid){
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
  end() // One shared state replaces all three original rANS headers.
  let i=0
  for(const count of counts){
   for(let k=0;k<count;k++,i++){
    if(!branch){
     // Predict the sign from signed left and upper filter neighbors.
     const step=i<4536?3:1
     const x=i%step,y=Math.floor(i/step)%3
     const sum=(x?signed(codes[i-1],3):0)+(y?signed(codes[i-step],3):0)
     const sign=sum<0?-1:1
     codes[i]=(symbol(Math.min(3,Math.abs(sum)),8,(codes[i]*sign)&7)*sign)&7
    }else{
     // Orient deltas towards the nearest end of the three-bit range.
     const ref=reference[i+off],sign=ref>=4?-1:1
     const room=ref>=4?ref-4:3-ref
     codes[i]=(symbol(10*branch+Math.min(branch,room),8,(codes[i]*sign)&7)*sign)&7
    }
    reference[i+off]=(reference[i+off]+codes[i])&7
   }
   end()
  }
  if(!readGrid)restore21(codes,section)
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
 literal(2325,2393);literal(2393,2943);config(2943,2968)
 grid(1,2968,3186,3)
 grid(2,3280,3998,2)
 literal(4124,4267);literal(4267,4408);literal(4408,4761)
 config(4761,4779);config(4779,4786);literal(4786,4787);config(4787,4791)
 literal(4791,4845);config(4845,4847);config(4847,4849)
 literal(4849,4965);literal(4965,4973)
}

// The first four bytes are the rANS state, followed by CRC-32. All
// adaptive alphabets start with a half-count per symbol. The decoder
// reconstructs frequencies solely from preceding decoded symbols.
function expand21(bytes,report){
 if(!(bytes instanceof Uint8Array)||bytes.length<12)throw Error('Invalid compact weights')
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
 const model=new Uint8Array(4977),tables=new Map(),lower=1<<23
 let pos=8,state=view.getUint32(0,true),row=0,start=0
 if(state<lower||state>=lower*256)throw Error('Invalid compact state')
 function end(){
  if(report)report(row,start,pos-start)
  row++;start=pos
 }
 function advance(lo,hi){
  state=(state>>>16)*(hi-lo)+(state&65535)-lo
  while(state<lower){
   if(pos>=bytes.length-4)throw Error('Truncated compact weights')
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
 fields21(model,bits,symbol,end)
 if(pos!==bytes.length-4||state!==lower)throw Error('Invalid compact weight stream')
 if(view.getUint32(4,true)!==checksum21(model))throw Error('Invalid compact checksum')
 model.set(bytes.subarray(pos),4973)
 pos+=4;end()
 return model
}
