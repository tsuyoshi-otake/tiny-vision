'use strict'
const {createHybrid}=require('./hybrid.cjs')
const fs=require('node:fs'),path=require('node:path'),sharp=require('sharp')
async function main(){
 sharp.cache(false);sharp.concurrency(1)
 const [source,folder,mode,lane='0',stride='1']=process.argv.slice(2)
 const labels=JSON.parse(fs.readFileSync(path.join(source,'labels.json')))
 const mirror=mode.endsWith('-flip')
 const net=createHybrid({mode:mode.replace(/-flip$/,''),collect:true})
 const root=path.join(folder,mode)
 fs.mkdirSync(root,{recursive:true})
 let ms=0,count=0
 try{
  for(let i=+lane;i<labels.length;i+= +stride){
   const g=labels[i],key=String(g.id).padStart(12,'0')
   if(mirror&&i%10===0)continue
   const {data,info}=await sharp(path.join(source,'data',key+'.jpg')).flop(mirror).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   if(g.width!==info.width||g.height!==info.height)throw Error(key)
   const start=performance.now()
   const rows=await net.run(data,g.width,g.height)
   ms+=performance.now()-start
   fs.writeFileSync(path.join(root,key+'.json'),JSON.stringify({id:g.id,rows,stats:net.lastStats},(_,x)=>typeof x==='number'?+x.toFixed(6):x))
   if(++count%100===0)console.log(mode,lane,count,ms/count)
  }
 }finally{await net.close()}
 console.log(mode,lane,count,ms/count)
}
main().catch(e=>{console.error(e);process.exitCode=1})
