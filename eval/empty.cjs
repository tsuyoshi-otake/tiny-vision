const fs=require('fs'),sharp=require('sharp')
const data=JSON.parse(fs.readFileSync((process.env.PEOPLE_ROOT||'/tmp/peopledata')+'/bgtest8.json'))
const name=process.argv[2],old=name==='v7'
const Body=Function(fs.readFileSync((old?'ref':'person')+'/detector.js','utf8')+';return BodyDetector')()
const Mask=Function(fs.readFileSync('mask/mask.js','utf8')+';return HumanMask')()
const net=new Body(fs.readFileSync((old?'ref/vision-3k-v7.bin':'person/detector.bin')).subarray(0,old?2132:undefined),new Mask(fs.readFileSync('mask/mask.bin')))
sharp.cache(false);sharp.concurrency(1)
;(async()=>{
 const reuse=name==='strict'&&process.env.REUSE==='1'?JSON.parse(fs.readFileSync('results/v8-bgtest8.json')).rows:null
 const rows=[]
 for(let row of data){
  const {data:p,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  if(reuse&&reuse[rows.length].id!==row.id)throw Error('inconsistent sample')
  const boxes=reuse?reuse[rows.length].boxes.filter(b=>b.score>=1.2):net.detect(p,w,h,name==='strict'?1.2:.7,64)
  rows.push({id:row.id,count:boxes.length,boxes})
 }
 const metrics={name,images:rows.length,positive:rows.filter(r=>r.count>0).length,boxes:rows.reduce((s,r)=>s+r.count,0)}
 fs.writeFileSync('results/'+name+'-bgtest8.json',JSON.stringify({metrics,rows}))
 console.log(metrics)
})()
