const fs=require('node:fs'),sharp=require('sharp')
const dat=process.env.RGBA||'/tmp/t8/rgba'
const records=JSON.parse(fs.readFileSync((process.env.TEACH||'/tmp/teach')+'/eval/val8.json'))
sharp.cache(false);sharp.concurrency(1)
fs.mkdirSync(dat,{recursive:true})
;(async()=>{
 for(const r of records){
  const {data,info}=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  if(info.width!==r.width||info.height!==r.height||data.length!==r.width*r.height*4)throw Error('image dimensions')
  fs.writeFileSync(dat+'/'+r.key+'.rgba',data)
 }
})()
