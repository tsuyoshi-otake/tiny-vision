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
