// Candidate cache for development only. Use a loose cutoff before fusion.
const fs=require('fs'),sharp=require('sharp')
sharp.concurrency(1);sharp.cache(false)
const read=f=>fs.readFileSync(f),json=f=>JSON.parse(read(f)),base=process.env.PEOPLE_ROOT||'/tmp/peopledata',teach=process.env.TEACH||'/tmp/teach'
const {BodyDetector,HumanMask,phases}=Function(read('person/detector.js')+'\n'+read('mask/mask.js')+';return {BodyDetector,HumanMask,phases}')()
const det=new BodyDetector(read(process.env.DETECTOR||'person/detector.bin'),new HumanMask(read('mask/mask.bin')))
const out=process.env.VIEWS||process.env.T7||'/mnt/t7'
;(async()=>{
 let part=+process.argv[2],n=+process.argv[3]
 const examples=['dev4','dev','dev5','bgdev6'].flatMap(k=>json((k==='dev'?teach:base)+'/'+k+'.json').map(row=>({...row,bg:k==='bgdev6'})))
 const res=[]
 for(let i=part;i<examples.length;i+=n){
  let {file,id,gt,ignore,bg}=examples[i]
  const {data:p,info:{width:w,height:h}}=await sharp(file).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const views=phases.slice(0,+(process.env.PHASES||3)).map(phase=>det.single(p,w,h,-1.7,64,phase))
  res.push({i,id,gt,ignore:ignore||[],bg,views})
  if(res.length%40===0)console.log(part,i,res.length)
 }
 fs.writeFileSync(out+'/views'+part+'.json',JSON.stringify(res))
})()
