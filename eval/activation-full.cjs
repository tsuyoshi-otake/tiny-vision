// CPU-only F32 parity against the paired v14 loop. Count signed zero too.
// By default test all patterns where the polynomial branch can be taken.
'use strict'
const fs=require('node:fs'),path=require('node:path')
const source=fs.readFileSync(process.argv[2]||'person/network.js','utf8')
const {activate}=Function(source+';return {activate}')()
const ref=fs.readFileSync('release/tiny-vision-5k-v14.js','utf8')
const lo=ref.indexOf('for(let i=dst,end=i+u*v*16;'),hi=ref.indexOf('   let b=src;',lo)
if(lo<0||hi<lo)throw Error('baseline was modified')
const old=Function('a','start','end',ref.slice(lo,hi).replace('i=dst,end=i+u*v*16','i=start'))
const n=256*1024,bank1=new Float32Array(n),bank2=new Float32Array(n)
const x=new Uint32Array(bank1.buffer),y=new Uint32Array(bank2.buffer)
const limit=source.includes('Math.abs(x)<=4')?0x40800000:0x41000000
const lower=process.argv.includes('--normal')?0x33000000:0
let count=0
const t=performance.now()
for(let k=lower;k<=limit;k+=n/2){
 for(let j=0;j<n;j+=2){
  x[j]=k+(j>>1)
  x[j+1]=x[j]^0x80000000
 }
 y.set(x)
 old(bank1,0,n)
 activate(bank2,0,n)
 for(let i=0;i<n;i++)if(x[i]!==y[i])
  throw Error('Mismatch at '+((k+(i>>1))|(i%2?0x80000000:0))+' '+bank1[i]+' '+bank2[i])
 count+=n
 if(!(count%(256*1024*1024)))console.log(count,'patterns',((performance.now()-t)/1e3).toFixed(2),'s')
}
console.log('All equal on',process.version,process.arch,count,'signed f32 patterns',lower.toString(16),'through',limit.toString(16),((performance.now()-t)/1e3).toFixed(2),'s')
