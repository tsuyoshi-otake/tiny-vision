'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const src=fs.readFileSync(path.join(__dirname,'person/compact21.js'),'utf8')
const {fields21,expand21,checksum21}=Function(src+';return {fields21,expand21,checksum21}')()

function readGrid(bytes,n){
 const f=Array.from(bytes.subarray(0,7))
 f.push(256-f.reduce((x,y)=>x+y))
 assert(f.every(x=>x>0),'Invalid grid frequencies')
 const starts=[],table=new Uint8Array(256)
 for(let i=0,k=0;i<8;i++){
  starts[i]=k;table.fill(i,k,k+f[i]);k+=f[i]
 }
 let state=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength).getUint32(7,true),p=11
 const out=new Uint8Array(n)
 for(let i=0;i<n;i++){
  const b=state&255,v=table[b]
  state=(state>>>8)*f[v]+b-starts[v]
  while(state<(1<<23)){
   if(p>=bytes.length)throw Error('Truncated v20 grid')
   state=state*256+bytes[p++]
  }
  out[i]=v
 }
 assert.equal(state,1<<23)
 assert.equal(p,bytes.length)
 return out
}

function pack21(bytes,report){
 if(!(bytes instanceof Uint8Array)||bytes.length!==4977)throw Error('Expected v20 weights')
 const events=[],tables=new Map()
 function bits(value,n){
  if(n){
   const scale=1<<(16-n)
   events.push([(value&((1<<n)-1))*scale,scale])
  }
  return value&((1<<n)-1)
 }
 function symbol(id,n,value){
  let t=tables.get(id)
  if(!t){t=new Uint32Array(n+1).fill(1);t[n]=n;tables.set(id,t)}
  assert(Number.isInteger(value)&&value>=0&&value<n)
  let c=0
  for(let i=0;i<value;i++)c+=t[i]
  const lo=Math.floor(c*65536/t[n])
  events.push([lo,Math.floor((c+t[value])*65536/t[n])-lo])
  t[value]+=2;t[n]+=2
  return value
 }
 fields21(new Uint8Array(bytes),bits,symbol,()=>{},readGrid)
 const stack=[]
 let state=1<<23
 for(let i=events.length-1;i>=0;i--){
  const [lo,freq]=events[i]
  while(state>=freq*32768){stack.push(state&255);state>>>=8}
  state=Math.floor(state/freq)*65536+state%freq+lo
 }
 const result=Buffer.alloc(12+stack.length)
 result.writeUInt32LE(state)
 result.writeUInt32LE(checksum21(bytes),4)
 result.set(stack.reverse(),8)
 result.set(bytes.subarray(-4),result.length-4)
 assert.deepEqual(Buffer.from(expand21(result,report)),Buffer.from(bytes),'v20 round trip')
 return result
}
module.exports=pack21
module.exports.expand21=expand21
