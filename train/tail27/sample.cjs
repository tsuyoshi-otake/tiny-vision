// Keep all nine-nearest-center neighborhoods, hard negatives, and a
// stratified sample of the rest. The calibration split is sampled separately.
'use strict'
const {tap}=require('./tap.cjs')
const {batch}=require('../wide26/batch.cjs')
function make(){
 const engine=tap()
 return (row,p)=>{
  const {width:w,height:h}=row,levels=[],blocks=[]
  const candidates=engine.run(p,w,h,(a,b,W,H,s,top)=>{
   const ids=new Set()
   for(let i=0;i<top.length;i+=18)ids.add(top[i+5])
   for(const g of row.gt){
    const x=Math.round((g.x+g.w*.5)/s-1.5),y=Math.round((g.y+g.h*.5)/s-5.5)
    if(g.h<5*s||g.h>28*s)continue
    for(let j=Math.max(0,y-3);j<=Math.min(y+3,H-1);j++)
     for(let i=Math.max(0,x-3);i<=Math.min(x+3,W-1);i++)ids.add(j*W+i)
   }
   for(let i=0;i<80;i++)ids.add(Math.floor((i+.5)*W*H/80))
   const v=new Float32Array(ids.size*65)
   let o=0
   for(const k of ids){
    v[o++]=k
    for(let t=0;t<3;t++){
     const j=16*(k+2*t*W)
     v.set(a.subarray(j,j+16),o);o+=16
    }
    v.set(b.subarray(k*16,k*16+16),o);o+=16
   }
   levels.push([W,H,s,ids.size])
   blocks.push(Buffer.from(v.buffer))
  })
  const base=candidates.filter(b=>b.score>=.7)
  return Buffer.concat([Buffer.from(JSON.stringify({id:row.id,levels,base})+'\n'),...blocks])
 }
}
if(require.main===module)batch(__filename,make).catch(e=>{console.error(e);process.exitCode=1})
module.exports={make}
