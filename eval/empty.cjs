const fs=require('fs'),sharp=require('sharp')
const data=JSON.parse(fs.readFileSync((process.env.PEOPLE_ROOT||'/tmp/peopledata')+'/bgtest8.json'))
const name=process.argv[2],{person:net,coverage}=require('./model.cjs')(name)
sharp.cache(false);sharp.concurrency(1)
;(async()=>{
 const reuse=name==='strict'&&process.env.REUSE==='1'?JSON.parse(fs.readFileSync('results/v8-bgtest8.json')).rows:null
 const rows=[]
 for(let row of data){
  const {data:p,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  if(reuse&&reuse[rows.length].id!==row.id)throw Error('inconsistent sample')
  const boxes=reuse?reuse[rows.length].boxes.filter(b=>b.score>=1.2):net.detect(p,w,h,name==='strict'?1.2:.7,64,name==='v11fast',['v11wide','v11plus'].includes(name)?coverage:null)
  rows.push({id:row.id,count:boxes.length,boxes})
 }
 const metrics={name,images:rows.length,positive:rows.filter(r=>r.count>0).length,boxes:rows.reduce((s,r)=>s+r.count,0)}
 fs.writeFileSync('results/'+name+'-bgtest8.json',JSON.stringify({metrics,rows}))
 console.log(metrics)
})()
