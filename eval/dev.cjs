// Score production code on the validation images and the controls at once.
const fs=require('node:fs'),sharp=require('sharp')
const read=f=>fs.readFileSync(f),load=f=>JSON.parse(read(f))
const Tiny=require('../release/tiny-vision-3k-v8.js')
const net=new Tiny(read('release/vision-3k-v8.bin'))
const base=process.env.PEOPLE_ROOT||'/tmp/peopledata',teach=process.env.TEACH||'/tmp/teach'
const f=Function(read('person/grid.js')+';return iou')()
sharp.cache(false);sharp.concurrency(1)
;(async()=>{
 const sums=[]
 for(let part of process.argv.slice(2)){
  const rows=load((part==='dev'?teach:base)+'/'+part+'.json')
  const results=[]
  for(let r of rows){
   const {data,info:{width:w,height:h}}=await sharp(r.file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
   const boxes=net.run(data,w,h,{masks:false,threshold:.7}),seen=new Set(),scores=[]
   for(let b of boxes){
    let q=.5,hit=-1
    r.gt.forEach((g,i)=>{let s=f(b,g);if(s>=q&&!seen.has(i)){q=s;hit=i}})
    if(hit>=0)seen.add(hit)
    else if((r.ignore||[]).some(g=>f(g,b)>=.5))continue
    scores.push([b.score,+(hit>=0)])
   }
   results.push({id:r.id,gt:r.gt.length,scores})
  }
  fs.writeFileSync('results/cal-'+part+'.json',JSON.stringify(results))
  console.log(part,results.length)
 }
})()
