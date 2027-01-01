// node hl/refine/extract-delta.cjs TRAINSET RUN local   (repeat for local-flip)
// Requires the original candidates produced by hl/hybrid/extract.cjs.
'use strict'
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
const TinyVision=require('../../release/tiny-vision-5k-v26.2.js')
const {sweep,extra168}=require('./local.cjs')
async function main(){
 const [source,folder,mode]=process.argv.slice(2)
 if(!['local','local-flip'].includes(mode))throw Error('Expected local or local-flip')
 sharp.concurrency(1)
 sharp.cache(false)
 const net=new TinyVision(fs.readFileSync(path.resolve(__dirname,'../../release/vision-5k-v26.bin')))
 const labels=JSON.parse(fs.readFileSync(path.join(source,'labels.json')))
 const mirror=mode.endsWith('-flip')
 const fd=fs.openSync(path.join(folder,mode+'.f16'),'w')
 let count=0
 try{
  for(let i=0;i<labels.length;i++){
   if(mirror&&i%10===0)continue
   const {id,width:w,height:h}=labels[i],key=String(id).padStart(12,'0')
   const record=JSON.parse(fs.readFileSync(path.join(folder,mode,key+'.json')))
   if(record.id!==id)throw Error(key)
   const {rows,stats}=record
   if(!rows.length)continue
   const p=await sharp(path.join(source,'data',key+'.jpg')).flop(mirror)
    .toColourspace('srgb').ensureAlpha().raw().toBuffer()
   // HL proposals appear in their original order and have integer coordinates.
   const hl=rows.filter(q=>q.feats[3]===1).map(({box:[x,y,w,h]})=>({x,y,w,h}))
   if(hl.length!==stats.checked||p.length!==4*w*h)throw Error(key)
   const raw=sweep(net,p,w,h,hl,{scans:0,inputCells:0,cells:0})
   try{
    const result=new Float16Array(rows.length*168)
    rows.forEach((row,j)=>result.set(extra168(row.box,raw,net,w,h),j*168))
    if(fs.writeSync(fd,new Uint8Array(result.buffer))!==result.byteLength)throw Error('Incomplete write')
   }finally{net.kernels.end()}
   count+=rows.length
  }
 }finally{fs.closeSync(fd)}
 console.log(mode,count)
}
main().catch(e=>{console.error(e);process.exitCode=1})
