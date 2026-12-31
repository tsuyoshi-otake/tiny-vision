const fs=require('fs'),sharp=require('sharp')
const data=JSON.parse(fs.readFileSync((process.env.PEOPLE_ROOT||'/tmp/peopledata')+'/bgtest8.json'))
const name=process.argv[2]||'v25',load=require('./model.cjs'),net=load(name)
const {source,options}=load.preset(name)
sharp.cache(false);sharp.concurrency(1)
;(async()=>{
 const reuse=name!==source&&options.threshold===1.2&&process.env.REUSE==='1'?JSON.parse(fs.readFileSync('results/'+source+'-bgtest8.json')).rows:null
 const rows=[]
 for(let row of data){
  const {data:p,info:{width:w,height:h}}=await sharp(row.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  if(reuse&&reuse[rows.length].id!==row.id)throw Error('inconsistent sample')
  const boxes=reuse?reuse[rows.length].boxes.filter(b=>b.score>=options.threshold):net.run(p,w,h,['v13','v14','v15','v16','v17','v18','v19','v20','v21','v22','v23','v24','v25'].includes(source)?options:{...options,masks:false})
  rows.push({id:row.id,count:boxes.length,boxes})
 }
 const metrics={name,images:rows.length,positive:rows.filter(r=>r.count>0).length,boxes:rows.reduce((s,r)=>s+r.count,0)}
 fs.writeFileSync('results/'+name+'-bgtest8.json',JSON.stringify({metrics,rows}))
 console.log(metrics)
})()
