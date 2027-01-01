// Feature sampling never uses the fixed evaluation slices. Keep neighborhoods
// for both ATSS assignments plus hard and stratified background examples.
'use strict'
const {instrument}=require('./trace.cjs')
const {batch}=require('./batch.cjs')
function make(){
 const engine=instrument()
 return (row,p)=>{
  const {width:w,height:h}=row,levels=[],blocks=[]
  const base=engine.run(p,w,h,{},(a,W,H,s,top)=>{
   if(!top)throw Error('Training sampler requires WebAssembly SIMD')
   const ids=new Set()
   for(let i=0;i<top.length;i+=18)ids.add(top[i+5])
   for(const b of row.gt){
    const x=Math.round((b.x+b.w*.5)/s-1.5),y=Math.round((b.y+b.h*.5)/s-5.5)
    if(b.h<5*s||b.h>28*s)continue
    for(let j=Math.max(0,y-3);j<=Math.min(y+3,H-1);j++)
     for(let i=Math.max(0,x-3);i<=Math.min(x+3,W-1);i++)ids.add(j*W+i)
   }
   const n=W*H
   for(let i=0;i<40;i++)ids.add(Math.floor((i+.5)*n/40))
   const all=new Float32Array(ids.size*17)
   let offset=0
   for(const k of ids){all[offset++]=k;all.set(a.subarray(16*k,16*k+16),offset);offset+=16}
   levels.push([W,H,s,ids.size])
   blocks.push(Buffer.from(all.buffer))
  })
  return Buffer.concat([Buffer.from(JSON.stringify({id:row.id,levels,base})+'\n'),...blocks])
 }
}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
module.exports={make}
