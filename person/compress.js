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
