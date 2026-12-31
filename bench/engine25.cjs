// node bench/engine25.cjs PHOTO_DIR COUNT [photo | video]
// Time v25.2 and v25.3 in turn on the same photos in one process, so that
// other load and the clock speed affect both alike. Prints JSON.
'use strict'
const fs=require('node:fs'),path=require('node:path'),os=require('node:os'),sharp=require('sharp')
const [dir,count='60',mode='photo']=process.argv.slice(2)
const weights=fs.readFileSync('release/vision-5k-v25.bin'),versions=['25.2','25.3']
const nets=versions.map(v=>new (require('../release/tiny-vision-5k-v'+v+'.js'))(weights))
const options=mode==='video'?{fast:true}:{}
const mean=a=>a.reduce((x,y)=>x+y)/a.length,middle=a=>a.toSorted((x,y)=>x-y)[a.length>>1]
const round=x=>Math.round(10*x)/10
;(async()=>{
 const files=fs.readdirSync(dir).filter(f=>f.endsWith('.jpg')).sort(),images=[]
 if(!(count>=4&&count<=files.length))throw Error('Pass a folder with at least COUNT photos, COUNT >= 4')
 for(let i=0;i<count;i++){
  const {data,info}=await sharp(path.join(dir,files[Math.floor(i*files.length/count)])).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  images.push([data,info.width,info.height])
 }
 for(const image of images.slice(0,4))for(const net of nets)net.run(...image,options)
 const times=[[],[]]
 for(const [i,image] of images.entries())for(const k of i&1?[1,0]:[0,1]){
  const start=performance.now()
  nets[k].run(...image,options)
  times[k].push(performance.now()-start)
 }
 const row=t=>({mean:round(mean(t)),median:round(middle(t))})
 console.log(JSON.stringify({mode,photos:images.length,node:process.version,cpu:os.cpus()[0].model.trim(),
  'v25.2':row(times[0]),'v25.3':row(times[1]),speedup:round(mean(times[0])/mean(times[1]))}))
})()
